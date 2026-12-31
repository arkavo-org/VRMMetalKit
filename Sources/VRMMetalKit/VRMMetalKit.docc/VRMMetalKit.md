# ``VRMMetalKit``

High-performance loading, rendering, and animation of VRM 1.0 avatars on Apple platforms, built on Metal.

## Overview

VRMMetalKit is a Swift Package that loads VRM 1.0 (and 0.0 fallback) avatars, renders them with an MToon-compliant non-photorealistic pipeline, plays VRMA animations with humanoid retargeting, simulates SpringBone physics on the GPU, and drives expressions and body pose from ARKit.

Use VRMMetalKit when you need a self-contained, Metal-native avatar runtime on macOS 26+, iOS 26+, or visionOS 26+ — for example, a virtual presence app, a mixed-reality companion in an immersive space, an avatar-based recording tool, or a creator preview surface that must match VRM 1.0 spec behavior without depending on a web stack.

## Topics

### Essentials

- ``VRMMetalKit/VRMMetalKit``
- ``VRMModel``
- ``VRMSpecVersion``
- ``VRMConstants``
- ``VRMHumanoid``
- ``VRMHumanoidBone``
- ``VRMFirstPerson``
- ``VRMFirstPersonFlag``
- ``VRMLookAt``
- ``VRMExpressions``
- <doc:GettingStarted>

### Loading

- ``VRMLoadingOptions``
- ``VRMLoadingOptimization``
- ``VRMLoaderLimits``
- ``VRMLoadDiagnostic``
- ``VRMLoadingProgress``
- ``VRMLoadingPhase``
- ``GLTFParser``
- ``VRMExtensionParser``
- ``VRMNodeConstraint``
- ``BufferLoader``
- ``BufferPreloader``
- ``TextureLoader``
- ``ParallelMeshLoader``
- ``ParallelTextureLoader``
- ``ParallelMaterialLoader``
- <doc:LoadingVRMModels>

### glTF Internals

- ``GLTFDocument``
- ``GLTFAsset``
- ``GLTFScene``
- ``GLTFNode``
- ``GLTFMesh``
- ``GLTFMeshExtras``
- ``GLTFPrimitive``
- ``GLTFMorphTarget``
- ``GLTFMaterial``
- ``GLTFPBRMetallicRoughness``
- ``GLTFTextureInfo``
- ``GLTFNormalTextureInfo``
- ``GLTFOcclusionTextureInfo``
- ``GLTFKHRTextureTransform``
- ``GLTFTexture``
- ``GLTFImage``
- ``GLTFSampler``
- ``GLTFBuffer``
- ``GLTFBufferView``
- ``GLTFAccessor``
- ``GLTFSparse``
- ``GLTFSparseIndices``
- ``GLTFSparseValues``
- ``GLTFSkin``
- ``GLTFAnimation``
- ``GLTFAnimationChannel``
- ``GLTFAnimationTarget``
- ``GLTFAnimationSampler``
- ``AnyCodable``

### Rendering

- ``VRMRenderer``
- ``VRMRenderer/createAsync(device:config:)``
- ``VRMRenderer/warmUpPipelines(device:config:)``
- ``VRMRenderer/advanceSimulation(commandBuffer:)``
- ``VRMRenderer/VRMCameraMode``
- ``VRMRenderer/LightNormalizationMode``
- ``VRMRenderer/DetailLevel``
- ``RendererConfig``
- ``HairHighlightConfig``
- ``VRMPipelineCache``
- ``PipelineCacheError``
- ``VRMMesh``
- ``VRMPrimitive``
- ``VRMVertex``
- ``VRMNode``
- ``VRMSkin``
- ``VRMTexture``
- ``SilhouetteRenderConfig``
- ``firstPersonAnnotation(for:in:)``
- ``firstPersonAnnotationLookup(in:)``
- ``shouldRenderPrimitive(annotation:cameraMode:)``
- ``processFirstPersonAutoFlags(model:device:)``
- <doc:RenderingAvatars>
- <doc:DeterministicRendering>

### Materials

- ``VRMMaterial``
- ``VRMAlphaMode``
- ``VRMMaterial/PipelineCategory``
- ``VRMMToonMaterial``
- ``VRMOutlineWidthMode``
- ``MToonSpecularMode``
- ``VRMShadingShiftTexture``
- ``VRMMaterialColorBind``
- ``VRMMaterialColorType``
- ``VRMTextureTransformBind``
- ``MaterialReport``
- ``VRM0MaterialProperty``

#### Shader Wrappers

- ``MToonMaterialUniforms``
- ``MToonOutlineWidthMode``
- ``SpriteInstanceCPU``
- ``SpriteUniformsCPU``
- ``SpriteQuadMesh``

### Multi-Avatar Instancing and Crowds

- ``VRMAsset``
- ``VRMInstance``
- ``VRMRenderEngine``
- ``VRMCrowdRenderer``
- ``CrowdFrameStepper``
- ``CrowdMotionDriver``
- ``CrowdPlacement``
- ``CrowdContactClamp``

### Cosmetics and Live Authoring

- ``VRMModelEditor``
- ``VRMCosmeticAsset``
- ``VRMCosmeticMToonFallback``
- ``VRMAttachmentHandle``
- ``VRMAttachmentInstance``
- ``VRMAttachmentOptions``
- ``VRMAttachmentTransform``
- ``VRMProportionFitMode``
- ``VRMColliderRegion``
- ``VRMCosmeticColliderBinding``
- ``VRMSkeletonRemapper``
- ``VRMTextureLayerStack``
- ``VRMTextureLayer``
- ``VRMTextureSlot``
- ``VRMTextureBlendMode``
- ``VRMFinishOverride``
- ``VRMFaceLandmarks``
- ``VRMFaceLandmarkRegion``
- ``VRMFaceRegionUp``
- ``VRMUVRect``
- ``VRMHairQuality``
- ``VRMHairQualityProfile``
- ``VRMHairShadingTier``
- ``VRMHairStyle``
- ``VRMHairFitMetadata``
- ``VRMHairCosmeticOptions``
- ``VRMHairStrandAsset``
- ``VRMHairStrandGuide``
- ``VRMHairStrandControlPoint``
- ``VRMHairStrandSpace``
- ``VRMHairStrandHandle``
- ``VRMHairStrandInstance``
- ``VRMHairStrandOptions``
- ``VRMHairStrandGenerator``
- ``VRMCosmeticError``

### Editors

- <doc:EditorViewport>

### Animation

- <doc:AnimationAndRetargeting>

#### Animation Clips

- ``AnimationClip``
- ``JointTrack``
- ``MorphTrack``
- ``ExpressionTrack``
- ``NodeTrack``
- ``EulerAxis``

#### Animation Playback

- ``AnimationPlayer``
- ``VRMAnimationLoader``
- ``AnimationLibrary``
- ``VRMSkinningSystem``
- ``VRMAnimationState``
- ``VRMAnimationState/BoneTransform``
- ``VRMAnimationPresets``
- ``VRMMorphTargetSystem``
- ``VRMMorphTarget``
- ``ActiveMorph``

#### Animation Layers

- ``AnimationLayer``
- ``AnimationLayerCompositor``
- ``AnimationBlendMode``
- ``AnimationContext``
- ``LayerOutput``
- ``ProceduralBoneTransform``
- ``ProceduralConversationState``
- ``ARLookAtLayer``
- ``ExpressionLayer``
- ``IdleBreathingLayer``

#### IK and Constraints

- ``IKLayer``
- ``IKLayer/Side``
- ``IKLayer/GroundingMode``
- ``TwoBoneIKSolver``
- ``TwoBoneIKSolver/SolveResult``
- ``VRMHandClearanceController``
- ``VRMHandClearanceController/Configuration``
- ``ConstraintSolver``
- ``FootContactDetector``
- ``FootContactDetector/Config``
- ``FootContactDetector/FootState``

### Expressions and Gaze

- ``VRMExpressionController``
- ``VRMExpressionMixer``
- ``VRMLookAtController``
- ``VRMLookAtController/State``
- ``VRMLookAtTarget``
- ``VRMExpression``
- ``VRMExpressionPreset``
- ``VRMExpressionOverrideType``
- ``VRMMorphTargetBind``
- ``VRMLookAtType``
- ``VRMLookAtRangeMap``

### Physics

- ``VRMSpringBone``
- ``VRMSpring``
- ``VRMSpringJoint``
- ``VRMSpringBoneLimit``
- ``VRMSpringTipTravelLimit``
- ``VRMCollider``
- ``VRMColliderGroup``
- ``VRMColliderShape``
- ``VRMSpringBoneIntegrationMode``
- ``VRMSpringBoneCollisionPolicy``
- ``VRMSpringBoneChainTravelLimit``
- ``VRMSpringBoneChainSolverSnapshot``
- ``VRMSpringBoneSolverTraceSample``
- ``VRMRenderer/applySpringBoneForce(gravity:wind:duration:)``
- <doc:SpringBonePhysics>

#### GPU Buffers

- ``SpringBoneBuffers``
- ``SpringBoneGlobalParams``
- ``VRMSpringBoneIntegrationMode``
- ``VRMSpringBoneCollisionPolicy``
- ``SphereCollider``
- ``CapsuleCollider``
- ``PlaneCollider``

### ARKit

#### Face Driving

- ``ARKitFaceDriver``
- ``DriverStatistics``
- ``SourcePriorityStrategy``
- ``ARKitToVRMMapper``
- ``BlendShapeFormula``
- ``PerfectSyncMapper``
- ``PerfectSyncCapability``
- ``PerfectSyncCapability/DetectionResult``

#### Body Driving

- ``ARKitBodyDriver``
- ``ARKitBodyDriver/Statistics``
- ``ARKitBodyDriver/SourcePriority``
- ``ARKitSkeletonMapper``
- ``ARKitCoordinateConverter``

#### Sources and Data Types

- ``ARMetadataSource``
- ``ARFaceSource``
- ``ARBodySource``
- ``ARCombinedSource``
- ``ARKitBlendShape``
- ``ARKitFaceBlendShapes``
- ``ARKitJoint``
- ``ARKitBodySkeleton``

#### Smoothing

- ``SmoothingFilter``
- ``SmoothingConfig``
- ``SkeletonSmoothingConfig``
- ``FilterManager``
- ``SkeletonFilterManager``

- <doc:ARKitIntegration>
- <doc:DeviceDrivenAvatars>

### Performance

- ``PerformanceMetrics``
- ``PerformanceTracker``
- ``PerformanceTracker/StateChangeType``
- ``CharacterPrioritySystem``
- ``CharacterPrioritySystem/CharacterRole``
- ``CharacterPrioritySystem/CharacterState``
- ``CharacterPrioritySystem/RenderingDecision``
- ``CharacterPrioritySystem/PerformanceBudget``
- ``CharacterPrioritySystem/PriorityStatistics``
- ``SpriteCacheSystem``
- ``SpriteCacheSystem/CachedPose``
- ``SpriteCacheSystem/CacheStatistics``
- ``Frustum``
- ``AABBTransform``

### Utilities

- ``OrthographicCamera``
- ``OrthographicCamera/Preset``
- ``OrthographicCamera/Configuration``
- ``ZFightingThresholdCalculator``
- ``DepthBiasCalculator``

### Debug

- ``BoneTrajectoryDumper``
- ``BoneTrajectoryDumper/Sample``
- ``BoneTrajectoryDumper/Sink``
- ``BoneTrajectoryDumper/DumperError``

### Validation

- ``StrictLevel``
- ``RenderFilter``
- ``StrictValidator``
- ``ResourceIndices``
- ``MetalSizeConstants``
- <doc:StrictMode>

### Errors

- ``VRMError``
- ``StrictModeError``
- ``VRMRendererError``
- ``VRMSkinningError``
- ``VRMMaterialValidationError``
- ``VRMMorphTargetError``

### Metadata

- ``VRMMeta``
- ``VRMAvatarPermission``
- ``VRMCommercialUsage``
- ``VRMCreditNotation``
- ``VRMModifyPermission``

### Migration

- <doc:MigratingFromVRM0>
