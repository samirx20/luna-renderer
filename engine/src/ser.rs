//! LUNA-NEXT rank 3: the wavefront's shade queues as ray-tracing raygen launches with hardware Shader Execution
//! Reordering (`VK_EXT_ray_tracing_invocation_reorder`; wavefront.slang `rgWfShade`). Each SER shade kernel is a
//! one-stage ray-tracing pipeline (a raygen group only: the kernel traces with ray queries, so no miss or hit
//! shaders, and the miss / hit / callable tables are empty) on the path tracer's own pipeline layout, with a shader
//! binding table holding its one raygen record. renderer.rs launches it with `vkCmdTraceRaysIndirectKHR`, whose
//! width the intersect epilogue writes into the queue's indirect args (WF_P2_SER_*).
//!
//! The fallback is the compute kernel with the software Morton + material sorts: a device without the EXT extension
//! (vk_ctx `hw_ser` false), a kernel with no SER variant (`ser_spv` None), or a pipeline that fails to build (logged
//! once; that kernel stays on compute for the session).
//!
//! Standard: Karma XPU's and Cycles' OptiX SER: the shading call regrouped by material key before it runs. We do the
//! same through the cross-vendor Vulkan extension.

use ash::vk;

use crate::mem::GpuBuffer;
use crate::vk_ctx::VkContext;

/// The shade kernels built as SER raygen kernels too (build.rs SER_SHADE_KERNELS: `<key>_ser.spv`), by their
/// compute key.
const SER_SHADE_SPV: &[(&str, &[u8])] = &[
    ("wf_shade_ext", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_ext_ser.spv"))),
    ("wf_shade_simple", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_ser.spv"))),
    ("wf_shade_svm_fast8", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast8_ser.spv"))),
    ("wf_shade_svm_sss8", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss8_ser.spv"))),
    ("wf_shade_svm_fast16", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast16_ser.spv"))),
    ("wf_shade_svm_sss16", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss16_ser.spv"))),
    ("wf_shade_svm_fast", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast_ser.spv"))),
    ("wf_shade_svm_sss", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss_ser.spv"))),
    ("wf_shade_svm", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_ser.spv"))),
    // Luna (f): the spectral finals' shade kernels (with and without AOVs)
    ("wf_shade_simple_spectral", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_spectral_ser.spv"))),
    ("wf_shade_simple_aov_spectral", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_aov_spectral_ser.spv"))),
    ("wf_shade_svm_spectral", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_spectral_ser.spv"))),
    ("wf_shade_svm_aov_spectral", include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_aov_spectral_ser.spv"))),
];

/// The SER variant of compute shade kernel `key`, if one is built.
pub fn ser_spv(key: &str) -> Option<&'static [u8]> {
    SER_SHADE_SPV.iter().find(|e| e.0 == key).map(|e| e.1)
}

/// Whether compute shade kernel `key` has a SER variant (no SPIR-V touched: the keys alone).
pub fn has_ser(key: &str) -> bool {
    SER_SHADE_SPV.iter().any(|e| e.0 == key)
}

/// `v` rounded up to a multiple of `a` (a power of two or any positive number; 0 / 1 leave it).
pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

/// The raygen table's layout for one record: (the record's stride = its region's size, the buffer's size, so that a
/// record placed at the first `base_align`-aligned address inside it still fits). Vulkan: a raygen region's stride
/// equals its size; the region's address is a multiple of `shaderGroupBaseAlignment`; a record's stride a multiple of
/// `shaderGroupHandleAlignment`.
pub fn raygen_table(handle_size: u32, handle_align: u32, base_align: u32) -> (u64, u64) {
    let stride = align_up(align_up(handle_size as u64, handle_align as u64), base_align as u64);
    (stride, stride + base_align as u64)
}

/// The launch region of one SER kernel (its raygen record) and its pipeline.
#[derive(Clone, Copy)]
pub struct SerLaunch {
    pub pipeline: vk::Pipeline,
    pub raygen: vk::StridedDeviceAddressRegionKHR,
}

pub struct SerShadePipeline {
    pub pipeline: vk::Pipeline,
    module: vk::ShaderModule,
    sbt: GpuBuffer,
    raygen: vk::StridedDeviceAddressRegionKHR,
}

impl SerShadePipeline {
    /// Compiles a SER kernel into `cache` (on a kernel worker: no context, only the device's entry points).
    pub fn compile(
        device: &ash::Device,
        rt: &ash::khr::ray_tracing_pipeline::Device,
        cache: vk::PipelineCache,
        layout: vk::PipelineLayout,
        spv: &[u8],
    ) -> Result<(vk::Pipeline, vk::ShaderModule), String> {
        if spv.len() % 4 != 0 {
            return Err("SER kernel: SPIR-V length is not a multiple of 4".into());
        }
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(|e| format!("create_shader_module(rgWfShade): {e}"))?;
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::RAYGEN_KHR)
            .module(module)
            .name(c"rgWfShade")];
        let groups = [vk::RayTracingShaderGroupCreateInfoKHR::default()
            .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
            .general_shader(0)
            .closest_hit_shader(vk::SHADER_UNUSED_KHR)
            .any_hit_shader(vk::SHADER_UNUSED_KHR)
            .intersection_shader(vk::SHADER_UNUSED_KHR)];
        // recursion depth 1: the kernel calls no TraceRay (ray queries only); 1 is the smallest every driver takes
        let ci = [vk::RayTracingPipelineCreateInfoKHR::default()
            .stages(&stages)
            .groups(&groups)
            .max_pipeline_ray_recursion_depth(1)
            .layout(layout)];
        match unsafe { rt.create_ray_tracing_pipelines(vk::DeferredOperationKHR::null(), cache, &ci, None) } {
            Ok(p) => Ok((p[0], module)),
            Err(e) => {
                unsafe { device.destroy_shader_module(module, None) };
                Err(format!("create_ray_tracing_pipelines(rgWfShade): {e:?}"))
            }
        }
    }

    /// The compiled kernel (`compile`) with its raygen table; the kernel is destroyed when that can't be made.
    pub fn new(ctx: &VkContext, pipeline: vk::Pipeline, module: vk::ShaderModule) -> Result<Self, String> {
        let undo = |why: String| {
            unsafe {
                ctx.device.destroy_pipeline(pipeline, None);
                ctx.device.destroy_shader_module(module, None);
            }
            why
        };
        let rt = ctx.rt_pipeline.as_ref().ok_or_else(|| undo("SER needs VK_KHR_ray_tracing_pipeline (vk_ctx hw_ser)".into()))?;
        let hs = ctx.rt_handle_size;
        let handles = unsafe { rt.get_ray_tracing_shader_group_handles(pipeline, 0, 1, hs as usize) }
            .map_err(|e| undo(format!("get_ray_tracing_shader_group_handles: {e}")))?;
        let (stride, bytes) = raygen_table(hs, ctx.rt_handle_align, ctx.rt_base_align);
        let sbt = GpuBuffer::new(
            ctx,
            bytes,
            vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )
        .map_err(&undo)?;
        let at = align_up(sbt.device_address, ctx.rt_base_align as u64);
        let offset = (at - sbt.device_address) as usize;
        unsafe { std::ptr::copy_nonoverlapping(handles.as_ptr(), sbt.mapped.add(offset), hs as usize) };
        let raygen = vk::StridedDeviceAddressRegionKHR { device_address: at, stride, size: stride };
        Ok(SerShadePipeline { pipeline, module, sbt, raygen })
    }

    pub fn launch(&self) -> SerLaunch {
        SerLaunch { pipeline: self.pipeline, raygen: self.raygen }
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device.destroy_shader_module(self.module, None);
        }
        self.sbt.destroy(ctx);
    }
}

/// Records one SER shade launch: the kernel bound at the ray-tracing bind point with the path tracer's set and push
/// constants (`push_stages` covers raygen), traced `vkCmdTraceRaysIndirectKHR` with its width read from `args_addr`
/// (the queue's indirect args in gWfCounters, written by the intersect epilogue).
///
/// # Safety
/// `cmd` is recording; `ctx.rt_pipeline` is Some; `layout` / `set` are the path tracer's; `args_addr` points at
/// three u32 (width, 1, 1) the previous barrier made visible to indirect reads.
#[allow(clippy::too_many_arguments)]
pub unsafe fn record(ctx: &VkContext, cmd: vk::CommandBuffer, l: SerLaunch, layout: vk::PipelineLayout, set: vk::DescriptorSet, push_stages: vk::ShaderStageFlags, push: &[u8], args_addr: vk::DeviceAddress) {
    let Some(rt) = ctx.rt_pipeline.as_ref() else { return };
    ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::RAY_TRACING_KHR, l.pipeline);
    ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::RAY_TRACING_KHR, layout, 0, &[set], &[]);
    ctx.device.cmd_push_constants(cmd, layout, push_stages, 0, push);
    let empty = vk::StridedDeviceAddressRegionKHR::default();
    rt.cmd_trace_rays_indirect(cmd, &l.raygen, &empty, &empty, &empty, args_addr);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_raygen_table_fits_one_aligned_record() {
        // NVIDIA: 32-byte handles, 32 handle alignment, 64 base alignment
        assert_eq!(raygen_table(32, 32, 64), (64, 128));
        // AMD: 32 / 32 / 64 too; a device with 16-byte handles aligned to 32 and a 32 base
        assert_eq!(raygen_table(16, 32, 32), (32, 64));
        // whatever the buffer's address, the aligned record fits: offset < base_align, record = stride
        for (h, ha, ba) in [(32u32, 32u32, 64u32), (16, 32, 32), (48, 16, 256)] {
            let (stride, bytes) = raygen_table(h, ha, ba);
            assert_eq!(stride % ba as u64, 0, "the region's size is a base-alignment multiple");
            assert!(stride >= h as u64);
            assert!((ba as u64 - 1) + stride <= bytes, "an address up to base_align - 1 past aligned still fits");
        }
    }

    #[test]
    fn align_up_rounds_to_the_next_multiple() {
        assert_eq!(align_up(0, 64), 0);
        assert_eq!(align_up(1, 64), 64);
        assert_eq!(align_up(64, 64), 64);
        assert_eq!(align_up(65, 64), 128);
        assert_eq!(align_up(7, 0), 7);
        assert_eq!(align_up(7, 1), 7);
    }

    #[test]
    fn the_ser_kernels_are_the_built_ones() {
        for k in ["wf_shade_ext", "wf_shade_simple", "wf_shade_svm", "wf_shade_svm_sss8", "wf_shade_svm_fast16"] {
            assert!(has_ser(k), "{k}");
        }
        // Luna (f): every spectral shade kernel, its AOV builds too (a spectral final has no other)
        for k in [
            "wf_shade_simple_spectral",
            "wf_shade_simple_aov_spectral",
            "wf_shade_svm_spectral",
            "wf_shade_svm_aov_spectral",
        ] {
            assert!(has_ser(k), "{k}");
        }
        // the RGB AOV, core and hair kernels stay compute (their queues launch as compute, the epilogue counts both)
        for k in ["wf_shade_core", "wf_shade_core_noc", "wf_shade_svm_aov", "wf_shade_svm_hair8", "wf_shade_svm_core8"] {
            assert!(!has_ser(k), "{k}");
        }
    }
}
