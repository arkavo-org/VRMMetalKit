// Copyright 2026 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

// Exercise the inline github-script step with synthetic SDK messages.
const workflow = readFileSync(new URL('../.github/workflows/claude-code-review.yml', import.meta.url), 'utf8');
const step = workflow.split('id: diagnostics\n')[1].split('script: |\n')[1].split(/\n      \S/)[0];
const endpoint = 'repos/arkavo-org/VRMMetalKit/pulls/541/reviews';

async function diagnose(commands, failures = [], result = {}) {
  const records = [
    { type: 'assistant', message: { content: commands.map((command, i) => ({
      type: 'tool_use', id: String(i), name: 'Bash', input: { command }
    })) } },
    { type: 'user', message: { content: failures.map(([i, content]) => ({
      type: 'tool_result', tool_use_id: String(i), is_error: true, content
    })) } },
    { type: 'result', subtype: 'success', is_error: false, ...result }
  ];
  const output = {};
  const core = {
    setOutput(key, value) { output[key] = value; },
    summary: { addHeading() { return this; }, addRaw(text) { output.summary = text; return this; }, write() {} },
    warning(message) { output.warning = message; },
    setFailed(message) { output.failure = message; }
  };
  await runInNewContext('(async () => {\n' + step + '\n})()', {
    core, process: { env: { EXECUTION_FILE: 'fixture' } },
    require(name) {
      if (name === 'path') return {};
      assert.equal(name, 'fs');
      return { readFileSync: () => JSON.stringify(records) };
    }
  });
  assert.equal(output.summary, output.detail);
  assert.doesNotMatch(JSON.stringify(output), /PRIVATE|arkavo-org|decision.json/);
  return output;
}

test('review reads and updates do not count as new submissions', async () => {
  const output = await diagnose([
    'gh api ' + endpoint,
    'gh api --method GET ' + endpoint + ' --field per_page=100',
    'gh api ' + endpoint + '/123/dismissals --method PUT --input decision.json',
    'gh api ' + endpoint + ' --method POST --input decision.json'
  ]);
  assert.match(output.detail, /Review submissions: 1\./);
  assert.equal(output.status, 'complete');
});

test('failed review submissions stay visible and limit the review', async () => {
  const output = await diagnose([
    'gh api -X POST ' + endpoint,
    'gh api ' + endpoint + ' --input decision.json'
  ], [[0, 'PRIVATE'], [1, 'PRIVATE']]);
  assert.match(output.detail, /Review submissions: 2 \(2 failed\)/);
  assert.equal(output.status, 'limited');
});

test('diagnoses shell errors with fixed labels and deduplicates result IDs', async () => {
  const output = await diagnose([
    'gh pr checks 541', 'git diff HEAD^1 HEAD', 'PRIVATE command', 'gh api ' + endpoint
  ], [
    [0, [{ type: 'text', text: 'Exit code 8\nPRIVATE' }]],
    [1, "fatal: bad revision 'PRIVATE'"],
    [2, 'PRIVATE'], [2, 'PRIVATE'], [3, 'PRIVATE']
  ]);
  assert.equal(output.status, 'limited');
  assert.match(output.detail, /Review submissions: 0\./);
  assert.match(output.detail, /Tool errors: 4/);
  assert.match(output.detail, /checks pending/);
  assert.match(output.detail, /missing revision/);
  assert.match(output.detail, /review lookup/);
});

test('pending checks stay visible separately from failed submissions', async () => {
  const output = await diagnose(['gh pr checks 541'], [[0, 'Exit code 8\nPRIVATE']]);
  assert.equal(output.status, 'complete');
  assert.match(output.detail, /Tool errors: 1 \(Bash\/checks pending\)/);
  assert.match(output.detail, /Review submissions: 0\./);
});

test('permission denials and incomplete reviews remain distinct', async () => {
  const denied = await diagnose([], [], { permission_denials: [{ tool_name: 'PRIVATE' }] });
  assert.equal(denied.status, 'limited');
  assert.match(denied.warning, /permission denials: 1/);
  const failed = await diagnose([], [], { subtype: 'error_max_turns', is_error: true });
  assert.equal(failed.status, 'incomplete');
  assert.ok(failed.failure);
});

test('a successful action with no execution record is unverified', async () => {
  const heartbeat = workflow.split('id: diagnostics\n')[1].split('script: |\n')[2];
  let posted;
  const pulls = {};
  const issues = {
    listComments: async () => ({ data: [] }),
    createComment: async ({ body }) => { posted = body; }
  };
  await runInNewContext('(async () => {\n' + heartbeat + '\n})()', {
    process: { env: { REVIEW_OUTCOME: 'success', DIAGNOSTIC_STATUS: 'unavailable' } },
    github: { paginate: async () => [], rest: { issues, pulls } },
    context: { repo: {}, issue: { number: 541 }, payload: {}, sha: '1234567' }
  });
  assert.match(posted, /⚠️/);
  assert.match(posted, /No formal approval/);
});
