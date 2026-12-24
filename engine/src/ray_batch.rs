//! Rays for a caller that draws nothing: triangles in, then batches of rays in and hits out (the texture baker, core
//! bake_rt.cpp). It has a device of its own, with one small pipeline and none of the renderer's, so it shares no queue
//! with a view and may be called on any thread, one at a time.
//!
//! The triangles come in sets (the baker's matched parts), each a structure of its own, and a batch goes through one of
//! them. The structures are built once and kept for all the batches.
//!
//! Standard: Substance 3D Painter and Marmoset Toolbag bake on the card's ray tracing, the mesh's structure built once.

use ash::vk;

use crate::accel::{Blas, Tlas};
use crate::mem::GpuBuffer;
use crate::strand_ride::pipeline;
use crate::vk_ctx::VkContext;

/// A ray as the caller lays it: origin, nearest, direction, farthest.
pub const RAY: usize = 8;
/// A hit: distance (below 0: none), the triangle's number as bits, the weights of its second and third corner.
pub const HIT: usize = 4;

/// Rays a submission: waited for one by one, so that none runs near the seconds after which Windows resets the card.
const RUN: usize = 1 << 18;
const GROUP: u32 = 64;
const _: () = assert!(RUN as u32 / GROUP <= 65535);

const KERNELS: [(&str, &[u8]); 2] = [
    ("csTraceClosest", include_bytes!(concat!(env!("OUT_DIR"), "/trace_closest.spv")) as &[u8]),
    ("csTraceAny", include_bytes!(concat!(env!("OUT_DIR"), "/trace_any.spv")) as &[u8]),
];

/// The triangles of a set: the structure rays go through, and the one it is built over.
struct Set {
    blas: Blas,
    tlas: Tlas,
    bound: vk::DescriptorSet,
}

/// What a batch passes through on its way: `sent` and `answered` lie where the processor writes and reads them.
struct Buffers {
    sent: GpuBuffer,
    rays: GpuBuffer,
    hits: GpuBuffer,
    answered: GpuBuffer,
}

/// What is made on the device, a null handle where it isn't yet.
#[derive(Default)]
struct Made {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipes: [vk::Pipeline; KERNELS.len()],
    through: Option<Buffers>,
    /// (None: a set without a triangle, which every ray misses)
    sets: Vec<Option<Set>>,
}

pub struct RayBatch {
    ctx: VkContext,
    made: Made,
}

impl Drop for RayBatch {
    /// (A null handle is nothing to destroy. Every submission was waited for.)
    fn drop(&mut self) {
        let made = std::mem::take(&mut self.made);
        for s in made.sets.into_iter().flatten() {
            s.tlas.destroy(&self.ctx);
            s.blas.destroy(&self.ctx);
        }
        if let Some(b) = made.through {
            [b.sent, b.rays, b.hits, b.answered].into_iter().for_each(|b| b.destroy(&self.ctx));
        }
        let d = &self.ctx.device;
        unsafe {
            made.pipes.into_iter().for_each(|p| d.destroy_pipeline(p, None));
            d.destroy_pipeline_layout(made.layout, None);
            d.destroy_descriptor_pool(made.pool, None);
            d.destroy_descriptor_set_layout(made.dsl, None);
        }
    }
}

fn said(e: vk::Result) -> String {
    format!("ray batch: {e}")
}

impl RayBatch {
    /// `counts[i]` triangles a set, 9 floats each, the sets one after another in `verts`. Err: the card traces no rays,
    /// or has no room for them.
    pub fn new(verts: &[f32], counts: &[u64]) -> Result<Self, String> {
        let ctx = VkContext::new(true)?;
        if !ctx.supports_rt {
            return Err("ray batch: the card has no ray tracing".into());
        }
        // (dropped with whatever it has when a step fails)
        let mut me = RayBatch { ctx, made: Made::default() };
        me.make_pipelines(counts.len() as u32)?;
        me.make_buffers()?;
        let mut rest = verts;
        for &n in counts {
            let floats = usize::try_from(n).ok().and_then(|n| n.checked_mul(9)).filter(|&f| f <= rest.len());
            let (now, later) = rest.split_at(floats.ok_or("ray batch: fewer triangles than the sets say")?);
            rest = later;
            me.add_set(now, n)?;
        }
        Ok(me)
    }

    fn make_pipelines(&mut self, sets: u32) -> Result<(), String> {
        let binding = |b, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let (scene, list) = (vk::DescriptorType::ACCELERATION_STRUCTURE_KHR, vk::DescriptorType::STORAGE_BUFFER);
        let bindings = [binding(0, scene), binding(1, list), binding(2, list)];
        let sizes = [
            vk::DescriptorPoolSize::default().ty(scene).descriptor_count(sets.max(1)),
            vk::DescriptorPoolSize::default().ty(list).descriptor_count(2 * sets.max(1)),
        ];
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(4)];
        let d = &self.ctx.device;
        let made = &mut self.made;
        unsafe {
            made.dsl = d
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .map_err(said)?;
            made.pool = d
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(sets.max(1)).pool_sizes(&sizes), None)
                .map_err(said)?;
            let layouts = [made.dsl];
            let ask = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push);
            made.layout = d.create_pipeline_layout(&ask, None).map_err(said)?;
        }
        for (pipe, (entry, spv)) in made.pipes.iter_mut().zip(KERNELS) {
            *pipe = pipeline(&self.ctx, made.layout, entry, spv)?;
        }
        Ok(())
    }

    fn make_buffers(&mut self) -> Result<(), String> {
        let ctx = &self.ctx;
        let (rays, hits) = ((RUN * RAY * 4) as u64, (RUN * HIT * 4) as u64);
        let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (from, to, list) =
            (vk::BufferUsageFlags::TRANSFER_SRC, vk::BufferUsageFlags::TRANSFER_DST, vk::BufferUsageFlags::STORAGE_BUFFER);
        // (memory the processor caches, where there is some: it reads the other kind a word at a time)
        let read = |f| GpuBuffer::new(ctx, hits, to, f, false);
        let all = [
            GpuBuffer::new(ctx, rays, from, plain, false),
            GpuBuffer::new(ctx, rays, list | to, vk::MemoryPropertyFlags::DEVICE_LOCAL, false),
            GpuBuffer::new(ctx, hits, list | from, vk::MemoryPropertyFlags::DEVICE_LOCAL, false),
            read(plain | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|_| read(plain)),
        ];
        match all {
            [Ok(sent), Ok(rays), Ok(hits), Ok(answered)] => {
                self.made.through = Some(Buffers { sent, rays, hits, answered });
                Ok(())
            }
            all => {
                let mut why = String::new();
                for b in all {
                    match b {
                        Ok(b) => b.destroy(ctx),
                        Err(e) => why = e,
                    }
                }
                Err(why)
            }
        }
    }

    fn add_set(&mut self, verts: &[f32], count: u64) -> Result<(), String> {
        if count == 0 {
            self.made.sets.push(None);
            return Ok(());
        }
        let ctx = &self.ctx;
        let bytes: &[u8] = bytemuck::cast_slice(verts);
        let (most, largest) = limits(ctx);
        if count > most || bytes.len() as u64 > largest || count > u32::MAX as u64 / 3 {
            return Err(format!("ray batch: {count} triangles are more than one structure of this card holds"));
        }
        let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        if bytes.len() as u64 > ctx.vram_free_headroom() {
            return Err(format!("ray batch: no room on the card for {count} triangles"));
        }
        let corners = GpuBuffer::new_device_from_bytes(ctx, bytes, input, true)?;
        let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: corners.device_address })
            .vertex_stride(12)
            .max_vertex(count as u32 * 3 - 1)
            .index_type(vk::IndexType::NONE_KHR);
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })];
        let need = Blas::build_need(ctx, geoms, count as u32);
        let built = if need > ctx.vram_free_headroom() {
            Err(format!("ray batch: no room on the card to build {count} triangles"))
        } else {
            Blas::build_compacted(ctx, geoms, count as u32)
        };
        corners.destroy(ctx); // the structure holds what it needs of them
        let blas = built?;
        let row = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR { matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: blas.device_address },
        };
        let tlas = match Tlas::build(ctx, None, &[row]) {
            Ok(t) => t,
            Err(e) => {
                blas.destroy(ctx);
                return Err(e);
            }
        };
        match self.bind(&tlas) {
            Ok(bound) => {
                self.made.sets.push(Some(Set { blas, tlas, bound }));
                Ok(())
            }
            Err(e) => {
                tlas.destroy(ctx);
                blas.destroy(ctx);
                Err(e)
            }
        }
    }

    fn bind(&self, tlas: &Tlas) -> Result<vk::DescriptorSet, String> {
        let through = self.made.through.as_ref().ok_or("ray batch: no buffers")?;
        let layouts = [self.made.dsl];
        let ask = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.made.pool).set_layouts(&layouts);
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&ask) }.map_err(said)?[0];
        let scenes = [tlas.handle];
        let mut scene = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&scenes);
        let rays = [vk::DescriptorBufferInfo::default().buffer(through.rays.buffer).range(vk::WHOLE_SIZE)];
        let hits = [vk::DescriptorBufferInfo::default().buffer(through.hits.buffer).range(vk::WHOLE_SIZE)];
        let write = |b| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(b);
        let writes = [
            write(0).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut scene),
            write(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&rays),
            write(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&hits),
        ];
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// `rays` (RAY floats each) through the triangles of `set`, their hits into `hits` (HIT floats each), in their order.
    /// `any`: whether there is a triangle in the way, not which is the nearest.
    pub fn trace(&self, set: usize, rays: &[f32], any: bool, hits: &mut [f32]) -> Result<(), String> {
        if rays.len() / RAY != hits.len() / HIT || rays.len() % RAY != 0 || hits.len() % HIT != 0 {
            return Err("ray batch: a hit for each ray".into());
        }
        let Some(set) = self.made.sets.get(set).ok_or("ray batch: no such set")? else {
            hits.chunks_exact_mut(HIT).for_each(|h| h.copy_from_slice(&[-1.0, f32::from_bits(u32::MAX), 0.0, 0.0]));
            return Ok(());
        };
        let through = self.made.through.as_ref().ok_or("ray batch: no buffers")?;
        for (rays, hits) in rays.chunks(RUN * RAY).zip(hits.chunks_mut(RUN * HIT)) {
            let (asked, answer) = (bytemuck::cast_slice::<f32, u8>(rays), bytemuck::cast_slice_mut::<f32, u8>(hits));
            // SAFETY: both are mapped, RUN rays long, and no copy of them is under way (submit_one_shot waits)
            unsafe { std::ptr::copy_nonoverlapping(asked.as_ptr(), through.sent.mapped, asked.len()) };
            let count = (rays.len() / RAY) as u32;
            self.ctx.submit_one_shot(|cmd| self.record(cmd, set.bound, through, any, count))?;
            unsafe { std::ptr::copy_nonoverlapping(through.answered.mapped, answer.as_mut_ptr(), answer.len()) };
        }
        Ok(())
    }

    fn record(&self, cmd: vk::CommandBuffer, bound: vk::DescriptorSet, b: &Buffers, any: bool, count: u32) {
        let d = &self.ctx.device;
        let (copy, trace) = (vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::COMPUTE_SHADER);
        let barrier = |src: (vk::PipelineStageFlags2, vk::AccessFlags2), dst: (vk::PipelineStageFlags2, vk::AccessFlags2)| {
            let m = [vk::MemoryBarrier2::default()
                .src_stage_mask(src.0)
                .src_access_mask(src.1)
                .dst_stage_mask(dst.0)
                .dst_access_mask(dst.1)];
            unsafe { d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&m)) };
        };
        let bytes = |floats: usize| [vk::BufferCopy::default().size(count as u64 * floats as u64 * 4)];
        unsafe {
            d.cmd_copy_buffer(cmd, b.sent.buffer, b.rays.buffer, &bytes(RAY));
            barrier((copy, vk::AccessFlags2::TRANSFER_WRITE), (trace, vk::AccessFlags2::SHADER_READ));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.made.pipes[any as usize]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.made.layout, 0, &[bound], &[]);
            d.cmd_push_constants(cmd, self.made.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&count));
            d.cmd_dispatch(cmd, count.div_ceil(GROUP), 1, 1);
            barrier((trace, vk::AccessFlags2::SHADER_WRITE), (copy, vk::AccessFlags2::TRANSFER_READ));
            d.cmd_copy_buffer(cmd, b.hits.buffer, b.answered.buffer, &bytes(HIT));
            barrier((copy, vk::AccessFlags2::TRANSFER_WRITE), (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ));
        }
    }
}

/// The most triangles a structure takes, and the largest buffer they may lie in.
fn limits(ctx: &VkContext) -> (u64, u64) {
    let mut structures = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut memory = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut structures).push_next(&mut memory);
    unsafe { ctx.instance.get_physical_device_properties2(ctx.physical_device, &mut all) };
    (structures.max_primitive_count, memory.max_memory_allocation_size.min(ctx.max_storage_buffer_range))
}
