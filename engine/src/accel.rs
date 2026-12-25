use ash::vk;
use crate::mem::GpuBuffer;
use crate::types::GpuVertex;
use crate::vk_ctx::VkContext;

// BLAS triangles read positions straight out of the shared vertex buffer: R32G32B32_SFLOAT at offset 0 of each
// 32-byte GpuVertex (stride = size_of::<GpuVertex>()); the packed normal / UV / tangent / colour after it are skipped.
const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);
const _: () = assert!(std::mem::offset_of!(GpuVertex, pos) == 0);

/// BLAS geometry flags. Opaque geometry skips any-hit entirely. Non-opaque geometry (alpha cutouts, glass and
/// other transmissive surfaces whose candidates the shaders visit) sets `NO_DUPLICATE_ANY_HIT_INVOCATION`: the
/// spec otherwise lets an implementation report the same primitive's candidate more than once per ray, and
/// `traceVisibilitySpectral` multiplies each glass candidate's transmittance into the shadow, so a duplicate
/// would square that triangle's attenuation.
pub fn blas_geometry_flags(opaque: bool) -> vk::GeometryFlagsKHR {
    if opaque {
        vk::GeometryFlagsKHR::OPAQUE
    } else {
        vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
    }
}

pub struct Blas {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: GpuBuffer,
    pub device_address: vk::DeviceAddress,
    /// `Some` = built with `ALLOW_UPDATE` (`Blas::build(.., updatable: true)`): the scratch an in-place refit
    /// (`Blas::cmd_update`) uses, sized for `update_scratch_size` + 256 alignment slack. `None` = a static (possibly
    /// compacted) BLAS that only a rebuild can change.
    pub update_scratch: Option<GpuBuffer>,
    /// LUNA-NEXT rank 14: built with opacity micromap states (`build_with_micromap`): its instances keep them.
    pub cutout: bool,
    /// The micromap it refers to, gone with it (None: every triangle took a special index, or no micromap).
    pub micromap: Option<Micromap>,
}

/// BLAS build flags. A sculpted / deformed mesh (`updatable`) adds `ALLOW_UPDATE` so a vertex-only edit refits it in
/// place (`MODE_UPDATE`) instead of rebuilding it; a refit must pass the same flags the build did.
fn blas_build_flags(updatable: bool) -> vk::BuildAccelerationStructureFlagsKHR {
    if updatable {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE
    } else {
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
    }
}

/// What an updatable BLAS is built from, and refitted from again while it moves.
#[derive(Clone, Copy, Debug)]
pub enum BlasInput {
    Triangles {
        vertex_bda: vk::DeviceAddress,
        index_bda: vk::DeviceAddress,
        vertex_offset: u32,
        vertex_count: u32,
        index_offset: u32,
        triangle_count: u32,
        opaque: bool,
    },
    /// strands: a box a segment (`Blas::build_curves`, CurvePath::Analytic)
    Boxes { bda: vk::DeviceAddress, count: u32 },
}

impl BlasInput {
    /// The triangles `first..first + count` of these, over the same vertices.
    pub fn run(self, first: u32, count: u32) -> Self {
        match self {
            BlasInput::Triangles { vertex_bda, index_bda, vertex_offset, vertex_count, index_offset, opaque, .. } => {
                let index_offset = index_offset + first * 3;
                BlasInput::Triangles { vertex_bda, index_bda, vertex_offset, vertex_count, index_offset, triangle_count: count, opaque }
            }
            boxes => boxes,
        }
    }

    pub fn count(&self) -> u32 {
        match *self {
            BlasInput::Triangles { triangle_count, .. } => triangle_count,
            BlasInput::Boxes { count, .. } => count,
        }
    }

    pub fn geometry(&self) -> vk::AccelerationStructureGeometryKHR<'static> {
        match *self {
            BlasInput::Triangles { vertex_bda, index_bda, vertex_offset, vertex_count, index_offset, opaque, .. } => {
                let v_stride = std::mem::size_of::<GpuVertex>() as u64;
                let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertex_bda + vertex_offset as u64 * v_stride })
                    .vertex_stride(v_stride)
                    .max_vertex(vertex_count.saturating_sub(1))
                    .index_type(vk::IndexType::UINT32)
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: index_bda + index_offset as u64 * 4 });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(blas_geometry_flags(opaque))
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
            }
            BlasInput::Boxes { bda, .. } => {
                let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: bda })
                    .stride(std::mem::size_of::<vk::AabbPositionsKHR>() as u64);
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })
            }
        }
    }
}

pub fn address_of(ctx: &VkContext, handle: vk::AccelerationStructureKHR) -> vk::DeviceAddress {
    let info = vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
    unsafe { ctx.accel_struct.get_acceleration_structure_device_address(&info) }
}

/// Structures built (or refitted) by `f` in a command buffer queued ahead of the frame: after the frames that traced them
/// and what was written for them, before all that traces them.
///
/// # Safety
/// `cmd` is recording.
pub unsafe fn around_builds(ctx: &VkContext, cmd: vk::CommandBuffer, f: impl FnOnce()) {
    let pre = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR | vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        )];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&pre)) };
    f();
    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post)) };
}

/// A geometry to build with others (`Blas::build_chunks`) and what it takes.
struct PreparedBlas<'a> {
    geoms: [vk::AccelerationStructureGeometryKHR<'a>; 1],
    /// triangles, boxes or swept spheres
    prim_cnt: u32,
    build_size: u64,
    scratch_size: u64,
}

impl<'a> PreparedBlas<'a> {
    fn new(ctx: &VkContext, geoms: [vk::AccelerationStructureGeometryKHR<'a>; 1], prim_cnt: u32) -> Self {
        let query_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(
                vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
                    | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION,
            )
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_struct.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &query_info,
                &[prim_cnt],
                &mut sizes,
            );
        }
        let (build_size, scratch_size) = (sizes.acceleration_structure_size, sizes.build_scratch_size.max(256));
        PreparedBlas { geoms, prim_cnt, build_size, scratch_size }
    }

    /// The memory its build takes, its room to work in too.
    fn need(&self) -> u64 {
        self.build_size + self.scratch_size + 256
    }
}

/// A mesh's triangles in the shared buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlasSpec {
    pub v_off: u32,
    pub v_cnt: u32,
    pub i_off: u32,
    pub tri_cnt: u32,
    pub opaque: bool,
}

/// Those buffers.
#[derive(Clone, Copy)]
pub struct BlasFrom {
    pub vertices: vk::DeviceAddress,
    pub indices: vk::DeviceAddress,
}

impl BlasFrom {
    fn prepare(&self, ctx: &VkContext, s: &BlasSpec) -> PreparedBlas<'static> {
        let v_stride = std::mem::size_of::<GpuVertex>() as u64;
        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: self.vertices + s.v_off as u64 * v_stride })
            .vertex_stride(v_stride)
            .max_vertex(s.v_cnt.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: self.indices + s.i_off as u64 * 4 });
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(blas_geometry_flags(s.opaque))
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri_data })];
        PreparedBlas::new(ctx, geoms, s.tri_cnt)
    }
}

/// What the BLASes built together may take of the card.
fn chunk_budget(ctx: &VkContext) -> u64 {
    (ctx.vram_free_headroom() / 3).clamp(64 * 1024 * 1024, 512 * 1024 * 1024)
}

/// How many of `needs`, from the first, are built together: as many as `budget` holds, and one at least.
fn chunk_len(needs: impl Iterator<Item = u64>, budget: u64) -> usize {
    let mut sum = 0u64;
    needs
        .take_while(|n| {
            let first = sum == 0;
            sum += n;
            first || sum <= budget
        })
        .count()
}

/// BLASes built together: first as large as they may come out, then copied into ones of the size they came out.
struct Chunk {
    made: Vec<Blas>,
    built_bytes: Vec<u64>,
    scratch: Option<GpuBuffer>,
    /// where in `scratch` each works
    at: Vec<u64>,
    /// the sizes they came out (null: they stay as they are)
    sizes: vk::QueryPool,
    smaller: Vec<(usize, Blas)>,
}

impl Chunk {
    fn new(ctx: &VkContext, prepared: &[PreparedBlas<'_>]) -> Result<Self, String> {
        let mut c = Chunk { made: Vec::new(), built_bytes: Vec::new(), scratch: None, at: Vec::new(), sizes: vk::QueryPool::null(), smaller: Vec::new() };
        let mut room = 0u64;
        for p in prepared {
            match Blas::unbuilt(ctx, p.build_size) {
                Ok(b) => c.made.push(b),
                Err(e) => {
                    c.destroy(ctx);
                    return Err(e);
                }
            }
            c.built_bytes.push(p.build_size);
            c.at.push(room);
            room += (p.scratch_size + 255) & !255;
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        match GpuBuffer::new(ctx, room + 256, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, true) {
            Ok(s) => c.scratch = Some(s),
            Err(e) => {
                c.destroy(ctx);
                return Err(e);
            }
        }
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(prepared.len() as u32);
        c.sizes = unsafe { ctx.device.create_query_pool(&ci, None) }.unwrap_or_default();
        Ok(c)
    }

    /// The builds, and the sizes they came out asked for.
    fn record_build(&self, ctx: &VkContext, cmd: vk::CommandBuffer, prepared: &[PreparedBlas<'_>]) {
        let Some(scratch) = self.scratch.as_ref() else { return };
        let base = (scratch.device_address + 255) & !255;
        let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR> = prepared
            .iter()
            .zip(&self.made)
            .zip(&self.at)
            .map(|((p, b), at)| {
                vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION)
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .dst_acceleration_structure(b.handle)
                    .geometries(&p.geoms)
                    .scratch_data(vk::DeviceOrHostAddressKHR { device_address: base + at })
            })
            .collect();
        let ranges: Vec<[vk::AccelerationStructureBuildRangeInfoKHR; 1]> =
            prepared.iter().map(|p| [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(p.prim_cnt)]).collect();
        let ranges: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = ranges.iter().map(|r| &r[..]).collect();
        unsafe {
            ctx.accel_struct.cmd_build_acceleration_structures(cmd, &infos, &ranges);
            if self.sizes == vk::QueryPool::null() {
                return;
            }
            let built = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR)];
            let stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
            ctx.device.cmd_pipeline_barrier(cmd, stage, stage, vk::DependencyFlags::empty(), &built, &[], &[]);
            let handles: Vec<vk::AccelerationStructureKHR> = self.made.iter().map(|b| b.handle).collect();
            ctx.device.cmd_reset_query_pool(cmd, self.sizes, 0, handles.len() as u32);
            let what = vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
            ctx.accel_struct.cmd_write_acceleration_structures_properties(cmd, &handles, what, self.sizes, 0);
        }
    }

    /// The builds are done: the room they worked in goes, and those that came out smaller get a place of that size.
    fn make_smaller(&mut self, ctx: &VkContext) {
        if let Some(s) = self.scratch.take() {
            s.destroy(ctx);
        }
        if self.sizes == vk::QueryPool::null() {
            return;
        }
        let mut sizes = vec![0u64; self.made.len()];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        if unsafe { ctx.device.get_query_pool_results(self.sizes, 0, &mut sizes, flags) }.is_ok() {
            for (i, (&now, &was)) in sizes.iter().zip(&self.built_bytes).enumerate() {
                if now > 0 && now < was {
                    self.smaller.extend(Blas::unbuilt(ctx, now).ok().map(|b| (i, b)));
                }
            }
        }
    }

    fn record_copies(&self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        for (i, to) in &self.smaller {
            let info = vk::CopyAccelerationStructureInfoKHR::default()
                .src(self.made[*i].handle)
                .dst(to.handle)
                .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
            unsafe { ctx.accel_struct.cmd_copy_acceleration_structure(cmd, &info) };
        }
    }

    /// What was made; `copied`: the smaller ones stand in for those they were copied from.
    fn take(mut self, ctx: &VkContext, copied: bool) -> Vec<Blas> {
        for (i, small) in std::mem::take(&mut self.smaller) {
            let not_kept = if copied { std::mem::replace(&mut self.made[i], small) } else { small };
            not_kept.destroy(ctx);
        }
        let made = std::mem::take(&mut self.made);
        self.destroy(ctx);
        made
    }

    fn destroy(self, ctx: &VkContext) {
        for b in self.made.into_iter().chain(self.smaller.into_iter().map(|s| s.1)) {
            b.destroy(ctx);
        }
        if let Some(s) = self.scratch {
            s.destroy(ctx);
        }
        if self.sizes != vk::QueryPool::null() {
            unsafe { ctx.device.destroy_query_pool(self.sizes, None) };
        }
    }
}

/// `build_batch` on a queue of its own (`VkContext::build_queue`), beside the pictures: nothing waits for it. `poll` takes
/// it a step on when the card is through with the last. The shared buffers' triangles stay as they are until it is done
/// or `finish` has waited for it.
pub struct BuildAside {
    from: BlasFrom,
    specs: Vec<BlasSpec>,
    /// how many of `specs` are built, or in `chunk`
    begun: usize,
    chunk: Option<Chunk>,
    /// the card is at the chunk's copies (else at its builds)
    copying: bool,
    made: Vec<Blas>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// the card has been given something and hasn't been waited for
    given: bool,
    started: std::time::Instant,
}

impl BuildAside {
    /// None: the card has no such queue. Whatever wrote the triangles is done.
    pub fn start(ctx: &VkContext, from: BlasFrom, specs: Vec<BlasSpec>) -> Result<Option<Self>, String> {
        let Some((_, family)) = ctx.build_queue else { return Ok(None) };
        let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = unsafe { ctx.device.create_command_pool(&ci, None) }.map_err(|e| format!("a pool for builds: {e}"))?;
        let mut b = BuildAside {
            from,
            specs,
            begun: 0,
            chunk: None,
            copying: false,
            made: Vec::new(),
            pool,
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            given: false,
            started: std::time::Instant::now(),
        };
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let begun = (|| {
            b.cmd = unsafe { ctx.device.allocate_command_buffers(&ai) }.map_err(|e| format!("a command buffer for builds: {e}"))?[0];
            b.fence = unsafe { ctx.device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| format!("a fence for builds: {e}"))?;
            b.next_chunk(ctx)
        })();
        match begun {
            Ok(()) => Ok(Some(b)),
            Err(e) => {
                b.destroy(ctx);
                Err(e)
            }
        }
    }

    pub fn started(&self) -> std::time::Instant {
        self.started
    }

    fn next_chunk(&mut self, ctx: &VkContext) -> Result<(), String> {
        let prepared: Vec<PreparedBlas> = self.specs[self.begun..].iter().map(|s| self.from.prepare(ctx, s)).collect();
        let now = &prepared[..chunk_len(prepared.iter().map(PreparedBlas::need), chunk_budget(ctx))];
        let chunk = self.chunk.insert(Chunk::new(ctx, now)?);
        self.begun += now.len();
        self.copying = false;
        let chunk = &*chunk;
        ctx.submit_build(self.cmd, self.fence, |cmd| chunk.record_build(ctx, cmd, now))?;
        self.given = true;
        Ok(())
    }

    /// The card is through with what it was given: the next thing is given to it. True: that was all.
    fn step(&mut self, ctx: &VkContext) -> Result<bool, String> {
        let Some(mut chunk) = self.chunk.take() else { return Ok(true) };
        if !self.copying {
            chunk.make_smaller(ctx);
            if !chunk.smaller.is_empty() {
                let sent = ctx.submit_build(self.cmd, self.fence, |cmd| chunk.record_copies(ctx, cmd));
                self.copying = true;
                self.given = sent.is_ok();
                self.chunk = Some(chunk);
                return sent.map(|()| false);
            }
        }
        self.made.extend(chunk.take(ctx, true));
        if self.begun == self.specs.len() {
            return Ok(true);
        }
        self.next_chunk(ctx).map(|()| false)
    }

    /// Whether all of it is built; asked now and then. On Err it is to be destroyed.
    pub fn poll(&mut self, ctx: &VkContext) -> Result<bool, String> {
        ctx.check_alive()?;
        while self.chunk.is_some() {
            if unsafe { ctx.device.get_fence_status(self.fence) } == Ok(false) {
                return Ok(false);
            }
            ctx.wait_fences_at(&[self.fence], "a build aside")?; // (done, or the card is lost)
            self.given = false;
            if self.step(ctx)? {
                break;
            }
        }
        Ok(true)
    }

    /// Waited for, to its end.
    pub fn finish(&mut self, ctx: &VkContext) -> Result<(), String> {
        while self.chunk.is_some() {
            ctx.wait_fences_at(&[self.fence], "a build aside")?;
            self.given = false;
            self.step(ctx)?;
        }
        Ok(())
    }

    /// The BLASes, in the order of the specs (`poll` said they are there).
    pub fn take(mut self, ctx: &VkContext) -> Vec<Blas> {
        let made = std::mem::take(&mut self.made);
        self.destroy(ctx);
        made
    }

    /// With what it made. One the card may still be at is left to the driver with it (it no longer answers).
    pub fn destroy(self, ctx: &VkContext) {
        if ctx.is_lost() || (self.given && ctx.wait_fences_at(&[self.fence], "a build aside, let go").is_err()) {
            return;
        }
        for b in self.made {
            b.destroy(ctx);
        }
        if let Some(c) = self.chunk {
            c.destroy(ctx);
        }
        unsafe {
            ctx.device.destroy_fence(self.fence, None);
            ctx.device.destroy_command_pool(self.pool, None);
        }
    }
}

impl Blas {
    /// A structure of `bytes` with nothing built in it yet.
    pub fn unbuilt(ctx: &VkContext, bytes: u64) -> Result<Self, String> {
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let buffer = GpuBuffer::new(ctx, bytes, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, true)?;
        let ci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.buffer)
            .size(bytes)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        let (handle, buffer) = structure_in(ctx, buffer, &ci, "BLAS")?;
        let device_address = address_of(ctx, handle);
        Ok(Self { handle, buffer, device_address, update_scratch: None, cutout: false, micromap: None })
    }

    /// In the place of a mesh whose tree is in parts (clay_tree.rs): no structure, so an instance of it is an inactive one.
    pub fn none() -> Self {
        let buffer = GpuBuffer {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 0,
            device_address: 0,
            mapped: std::ptr::null_mut(),
            win32_handle: 0,
            ext_fd: -1,
        };
        Self { handle: vk::AccelerationStructureKHR::null(), buffer, device_address: 0, update_scratch: None, cutout: false, micromap: None }
    }

    pub fn is_none(&self) -> bool {
        self.handle == vk::AccelerationStructureKHR::null()
    }

    pub fn build(
        ctx: &VkContext,
        vertex_bda: vk::DeviceAddress,
        index_bda: vk::DeviceAddress,
        vertex_offset: u32,
        vertex_count: u32,
        index_offset: u32,
        triangle_count: u32,
        opaque: bool,
        updatable: bool,
    ) -> Result<Self, String> {
        let v_stride = std::mem::size_of::<GpuVertex>() as u64;
        let v_addr = vertex_bda + (vertex_offset as u64) * v_stride;
        let i_addr = index_bda + (index_offset as u64) * 4;

        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: v_addr })
            .vertex_stride(v_stride)
            .max_vertex(vertex_count.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: i_addr });

        let geom_flags = blas_geometry_flags(opaque);
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(geom_flags)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri_data })];
        Self::build_geometry(ctx, &geoms, triangle_count, updatable)
    }

    /// LUNA-NEXT rank 5: a curves mesh's BLAS (curves.rs build_input at `input_bda`, `count` primitives), compacted:
    /// one procedural AABB per segment (`VkAabbPositionsKHR`, 24 bytes; the shaders intersect the exact curve), or one
    /// hardware linear swept sphere per piece (two (xyz, radius) vertices, VK_NV_ray_tracing_linear_swept_spheres).
    /// Opaque: strands have no cut-out.
    pub fn build_curves(
        ctx: &VkContext,
        path: crate::curves::CurvePath,
        input_bda: vk::DeviceAddress,
        count: u32,
    ) -> Result<Self, String> {
        match path {
            crate::curves::CurvePath::Analytic => {
                let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR { device_address: input_bda })
                    .stride(std::mem::size_of::<vk::AabbPositionsKHR>() as u64);
                let geoms = [vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(vk::GeometryFlagsKHR::OPAQUE)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs })];
                Self::build_compacted(ctx, geoms, count)
            }
            crate::curves::CurvePath::Lss => {
                if !ctx.supports_lss {
                    return Err("build_curves: swept spheres on a device without them".into());
                }
                let lss = crate::curves::lss_geometry_data(input_bda);
                let mut geom = vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(crate::curves::GEOMETRY_TYPE_LSS)
                    .flags(vk::GeometryFlagsKHR::OPAQUE);
                // the geometry union is unused for swept spheres: their data rides in pNext
                geom.geometry = unsafe { std::mem::zeroed() };
                geom.p_next = (&lss as *const crate::curves::LssGeometryDataNv).cast();
                Self::build_compacted(ctx, [geom], count)
            }
            crate::curves::CurvePath::Tubes => Err("build_curves: the tubes are triangles (Blas::build)".into()),
        }
    }

    /// The memory `build_compacted` takes while it builds.
    pub(crate) fn build_need(ctx: &VkContext, geoms: [vk::AccelerationStructureGeometryKHR<'_>; 1], prim_count: u32) -> u64 {
        PreparedBlas::new(ctx, geoms, prim_count).need()
    }

    /// One BLAS over `geoms`, built as `build_batch`'s are: compacted, for good.
    pub(crate) fn build_compacted(
        ctx: &VkContext,
        geoms: [vk::AccelerationStructureGeometryKHR<'_>; 1],
        prim_count: u32,
    ) -> Result<Self, String> {
        let mut made = Vec::with_capacity(1);
        let built = Self::build_chunks(ctx, &[PreparedBlas::new(ctx, geoms, prim_count)], &mut made);
        match (built, made.pop()) {
            (Ok(()), Some(b)) => Ok(b),
            (built, b) => {
                if let Some(b) = b {
                    b.destroy(ctx);
                }
                Err(built.err().unwrap_or_else(|| "a BLAS was not made".into()))
            }
        }
    }

    /// One BLAS over `geoms` (`prim_count` primitives in their one range), built on the GPU and waited for.
    fn build_geometry(
        ctx: &VkContext,
        geoms: &[vk::AccelerationStructureGeometryKHR],
        prim_count: u32,
        updatable: bool,
    ) -> Result<Self, String> {
        let triangle_count = prim_count;
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(blas_build_flags(updatable))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(geoms);

        let prim_counts = [triangle_count];
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_struct.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut sizes,
            );
        }

        let buffer = GpuBuffer::new(
            ctx,
            sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.buffer)
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL);
        let (handle, buffer) = structure_in(ctx, buffer, &as_ci, "BLAS")?;
        let mut made = Self { handle, buffer, device_address: 0, update_scratch: None, cutout: false, micromap: None };
        let scratch = match GpuBuffer::new(
            ctx,
            sizes.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        ) {
            Ok(b) => b,
            Err(e) => {
                made.destroy(ctx);
                return Err(e);
            }
        };

        let scratch_addr = (scratch.device_address + 255) & !255;
        let build_info_exec = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(triangle_count)];

        let built = ctx.submit_one_shot(|cmd| unsafe {
            ctx.accel_struct
                .cmd_build_acceleration_structures(cmd, &[build_info_exec], &[&range]);
        });
        scratch.destroy(ctx);

        // An updatable BLAS keeps a scratch for its refits (update_scratch_size is usually far below the build's).
        let update_scratch = built.and_then(|()| {
            if !updatable {
                return Ok(None);
            }
            GpuBuffer::new(
                ctx,
                sizes.update_scratch_size.max(16) + 256,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            )
            .map(Some)
        });
        made.update_scratch = match update_scratch {
            Ok(s) => s,
            Err(e) => {
                made.destroy(ctx);
                return Err(e);
            }
        };

        made.device_address = unsafe {
            ctx.accel_struct.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle),
            )
        };

        Ok(made)
    }

    /// An updatable BLAS over `input` (`cmd_update`, `build_again`), waited for.
    pub fn build_updatable(ctx: &VkContext, input: &BlasInput) -> Result<Self, String> {
        Self::build_geometry(ctx, &[input.geometry()], input.count(), true)
    }

    /// Records an in-place refit of this updatable BLAS to `input` as it lies now: as many primitives as it was built
    /// from, in their order. False (nothing recorded) for a static BLAS. The caller puts the barriers round it.
    ///
    /// # Safety
    /// `cmd` is recording; what `input` names is there until it has run.
    pub unsafe fn cmd_update(&self, ctx: &VkContext, cmd: vk::CommandBuffer, input: &BlasInput) -> bool {
        let Some(scratch) = self.update_scratch.as_ref() else { return false };
        let geoms = [input.geometry()];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(blas_build_flags(true))
            .mode(vk::BuildAccelerationStructureModeKHR::UPDATE)
            .src_acceleration_structure(self.handle)
            .dst_acceleration_structure(self.handle)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: (scratch.device_address + 255) & !255 });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(input.count())];
        unsafe { ctx.accel_struct.cmd_build_acceleration_structures(cmd, &[info], &[&range]) };
        true
    }

    /// Builds this updatable BLAS anew where it lies, over `input` as it is now: refits keep the tree of the pose it was
    /// built in, whose boxes grow and overlap as the shape goes away from it. Its address stays, so the instances do.
    /// Waited for. Err: it is as the last refit left it.
    pub fn build_again(&self, ctx: &VkContext, input: &BlasInput) -> Result<(), String> {
        if !self.updatable() {
            return Err("build again: a static BLAS".into());
        }
        let geoms = [input.geometry()];
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(blas_build_flags(true))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_struct.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &[input.count()],
                &mut sizes,
            );
        }
        if sizes.acceleration_structure_size > self.buffer.size {
            return Err("build again: another shape than it was built for".into());
        }
        let scratch = GpuBuffer::new(
            ctx,
            sizes.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let info = info
            .dst_acceleration_structure(self.handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: (scratch.device_address + 255) & !255 });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(input.count())];
        let built = ctx.submit_one_shot(|cmd| unsafe { ctx.accel_struct.cmd_build_acceleration_structures(cmd, &[info], &[&range]) });
        scratch.destroy(ctx);
        built
    }

    /// True when this BLAS was built with `ALLOW_UPDATE` and can be refit in place (`cmd_update`).
    pub fn updatable(&self) -> bool {
        self.update_scratch.is_some()
    }

    /// Memory-bounded chunked BLAS build + compaction: keeps transient build+scratch memory within
    /// a dynamic fraction of free VRAM while building & compacting each chunk in batched submissions.
    pub fn build_batch(ctx: &VkContext, from: &BlasFrom, specs: &[BlasSpec]) -> Result<Vec<Self>, String> {
        let prepared: Vec<PreparedBlas> = specs.iter().map(|s| from.prepare(ctx, s)).collect();
        let mut made: Vec<Self> = Vec::with_capacity(specs.len());
        match Self::build_chunks(ctx, &prepared, &mut made) {
            Ok(()) => Ok(made),
            // what a scene too big for the card had taken so far goes back: the next frame's try would find less
            Err(e) => {
                for b in made {
                    b.destroy(ctx);
                }
                Err(e)
            }
        }
    }

    /// Builds `prepared`, as many together as the free memory holds; `out` holds every BLAS made, also when it fails
    /// part way.
    fn build_chunks(ctx: &VkContext, prepared: &[PreparedBlas<'_>], out: &mut Vec<Self>) -> Result<(), String> {
        let budget = chunk_budget(ctx);
        let mut rest = prepared;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(chunk_len(rest.iter().map(PreparedBlas::need), budget));
            rest = later;
            let mut chunk = Chunk::new(ctx, now)?;
            if let Err(e) = ctx.submit_one_shot(|cmd| chunk.record_build(ctx, cmd, now)) {
                chunk.destroy(ctx);
                return Err(e);
            }
            // compacted before the next chunk takes its memory
            chunk.make_smaller(ctx);
            let copied = chunk.smaller.is_empty() || ctx.submit_one_shot(|cmd| chunk.record_copies(ctx, cmd)).is_ok();
            out.extend(chunk.take(ctx, copied));
        }
        Ok(())
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.accel_struct.destroy_acceleration_structure(self.handle, None);
        }
        self.buffer.destroy(ctx);
        if let Some(s) = self.update_scratch {
            s.destroy(ctx);
        }
        if let Some(m) = self.micromap {
            m.destroy(ctx);
        }
    }
}

/// The acceleration structure `ci` names, in its own `buffer`; refused, the buffer goes with it.
/// LUNA-NEXT rank 14: an opacity micromap (VK_EXT_opacity_micromap) and its storage; a BLAS built over it keeps
/// referring to it, so it lives until that BLAS goes (Blas::micromap).
pub struct Micromap {
    pub handle: vk::MicromapEXT,
    pub buffer: GpuBuffer,
    /// (count, subdivision level, format) per kind of entry its triangles use: what a BLAS over it must declare
    pub usage: Vec<vk::MicromapUsageEXT>,
}

/// The usage counts of a bake's entries (omm.rs Bake::triangles), one per (level, format).
pub fn micromap_usage(triangles: &[(u32, u16, u16)]) -> Vec<vk::MicromapUsageEXT> {
    let mut out: Vec<vk::MicromapUsageEXT> = Vec::new();
    for &(_, level, format) in triangles {
        match out.iter_mut().find(|u| u.subdivision_level == level as u32 && u.format == format as u32) {
            Some(u) => u.count += 1,
            None => out.push(vk::MicromapUsageEXT { count: 1, subdivision_level: level as u32, format: format as u32 }),
        }
    }
    out
}

impl Micromap {
    /// Builds a micromap from a bake's entries and data (at least one entry), on the GPU, waited for.
    pub fn build(ctx: &VkContext, bake: &crate::omm::Bake) -> Result<Self, String> {
        let omm = ctx.omm.as_ref().ok_or("opacity micromaps are not enabled on this device")?;
        if bake.triangles.is_empty() {
            return Err("Micromap::build: no entries".into());
        }
        let usage = micromap_usage(&bake.triangles);
        let tris: Vec<vk::MicromapTriangleEXT> = bake
            .triangles
            .iter()
            .map(|&(off, level, format)| vk::MicromapTriangleEXT { data_offset: off, subdivision_level: level, format })
            .collect();
        let tri_bytes = unsafe {
            std::slice::from_raw_parts(tris.as_ptr() as *const u8, tris.len() * std::mem::size_of::<vk::MicromapTriangleEXT>())
        };
        let input = vk::BufferUsageFlags::MICROMAP_BUILD_INPUT_READ_ONLY_EXT;
        let data_buf = GpuBuffer::new_device_from_bytes(ctx, &bake.data, input, true)?;
        let tri_buf = match GpuBuffer::new_device_from_bytes(ctx, tri_bytes, input, true) {
            Ok(b) => b,
            Err(e) => {
                data_buf.destroy(ctx);
                return Err(e);
            }
        };
        let mut info = vk::MicromapBuildInfoEXT::default()
            .ty(vk::MicromapTypeEXT::OPACITY_MICROMAP)
            .flags(vk::BuildMicromapFlagsEXT::PREFER_FAST_TRACE)
            .mode(vk::BuildMicromapModeEXT::BUILD)
            .usage_counts(&usage)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: data_buf.device_address })
            .triangle_array(vk::DeviceOrHostAddressConstKHR { device_address: tri_buf.device_address })
            .triangle_array_stride(std::mem::size_of::<vk::MicromapTriangleEXT>() as u64);
        let mut sizes = vk::MicromapBuildSizesInfoEXT::default();
        unsafe {
            (omm.fp().get_micromap_build_sizes_ext)(
                ctx.device.handle(),
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &info,
                &mut sizes,
            );
        }
        let cleanup_inputs = |ctx: &VkContext| {
            data_buf.destroy(ctx);
            tri_buf.destroy(ctx);
        };
        let buffer = match GpuBuffer::new(
            ctx,
            sizes.micromap_size.max(16),
            vk::BufferUsageFlags::MICROMAP_STORAGE_EXT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        ) {
            Ok(b) => b,
            Err(e) => {
                cleanup_inputs(ctx);
                return Err(e);
            }
        };
        let ci = vk::MicromapCreateInfoEXT::default()
            .buffer(buffer.buffer)
            .size(sizes.micromap_size)
            .ty(vk::MicromapTypeEXT::OPACITY_MICROMAP);
        let mut handle = vk::MicromapEXT::null();
        let made = unsafe { (omm.fp().create_micromap_ext)(ctx.device.handle(), &ci, std::ptr::null(), &mut handle) };
        if made != vk::Result::SUCCESS {
            buffer.destroy(ctx);
            cleanup_inputs(ctx);
            return Err(format!("vkCreateMicromapEXT: {made:?}"));
        }
        let made = Self { handle, buffer, usage: usage.clone() };
        let scratch = match GpuBuffer::new(
            ctx,
            sizes.build_scratch_size.max(16) + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        ) {
            Ok(b) => b,
            Err(e) => {
                made.destroy(ctx);
                cleanup_inputs(ctx);
                return Err(e);
            }
        };
        info = info
            .dst_micromap(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: (scratch.device_address + 255) & !255 });
        let built = ctx.submit_one_shot(|cmd| unsafe {
            (omm.fp().cmd_build_micromaps_ext)(cmd, 1, &info);
            // the BLAS build that follows reads the micromap
            let post = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::MICROMAP_BUILD_EXT)
                .src_access_mask(vk::AccessFlags2::MICROMAP_WRITE_EXT)
                .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .dst_access_mask(vk::AccessFlags2::MICROMAP_READ_EXT)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&post));
        });
        scratch.destroy(ctx);
        cleanup_inputs(ctx);
        match built {
            Ok(()) => Ok(made),
            Err(e) => {
                made.destroy(ctx);
                Err(e)
            }
        }
    }

    pub fn destroy(self, ctx: &VkContext) {
        if let Some(omm) = ctx.omm.as_ref() {
            unsafe { (omm.fp().destroy_micromap_ext)(ctx.device.handle(), self.handle, std::ptr::null()) };
        }
        self.buffer.destroy(ctx);
    }
}

impl Blas {
    /// LUNA-NEXT rank 14: a non-opaque triangle BLAS whose triangles carry opacity micromap states: `index_bda` =
    /// one i32 per triangle (an entry of `map` or a VkOpacityMicromapSpecialIndexEXT), in triangle order. `map` None
    /// = every index is a special one (no micromap needed, VK_NULL_HANDLE).
    pub fn build_with_micromap(
        ctx: &VkContext,
        vertex_bda: vk::DeviceAddress,
        index_bda: vk::DeviceAddress,
        vertex_offset: u32,
        vertex_count: u32,
        index_offset: u32,
        triangle_count: u32,
        map: Option<&Micromap>,
        omm_index_bda: vk::DeviceAddress,
    ) -> Result<Self, String> {
        let v_stride = std::mem::size_of::<GpuVertex>() as u64;
        let mut omm_link = vk::AccelerationStructureTrianglesOpacityMicromapEXT::default()
            .index_type(vk::IndexType::UINT32)
            .index_buffer(vk::DeviceOrHostAddressConstKHR { device_address: omm_index_bda })
            .index_stride(4)
            .base_triangle(0)
            .usage_counts(map.map_or(&[][..], |m| &m.usage[..]))
            .micromap(map.map_or(vk::MicromapEXT::null(), |m| m.handle));
        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertex_bda + vertex_offset as u64 * v_stride })
            .vertex_stride(v_stride)
            .max_vertex(vertex_count.saturating_sub(1))
            .index_type(vk::IndexType::UINT32)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: index_bda + index_offset as u64 * 4 })
            .push_next(&mut omm_link);
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(blas_geometry_flags(false))
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri_data })];
        Self::build_geometry(ctx, &geoms, triangle_count, false)
    }
}

fn structure_in(
    ctx: &VkContext,
    buffer: GpuBuffer,
    ci: &vk::AccelerationStructureCreateInfoKHR,
    what: &str,
) -> Result<(vk::AccelerationStructureKHR, GpuBuffer), String> {
    match unsafe { ctx.accel_struct.create_acceleration_structure(ci, None) } {
        Ok(h) => Ok((h, buffer)),
        Err(e) => {
            buffer.destroy(ctx);
            Err(format!("create_acceleration_structure ({what}): {e}"))
        }
    }
}

/// A TLAS's own buffer and its scratch (a refit's too), beside the instances `inst` already up; refused, all go.
fn tlas_buffers(
    ctx: &VkContext,
    sizes: &vk::AccelerationStructureBuildSizesInfoKHR,
    inst: GpuBuffer,
) -> Result<(GpuBuffer, GpuBuffer, GpuBuffer), String> {
    let card = |size, usage| GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, true);
    let buffer = match card(sizes.acceleration_structure_size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR) {
        Ok(b) => b,
        Err(e) => {
            inst.destroy(ctx);
            return Err(e);
        }
    };
    let scratch = sizes.build_scratch_size.max(sizes.update_scratch_size) + 256;
    match card(scratch, vk::BufferUsageFlags::STORAGE_BUFFER) {
        Ok(s) => Ok((buffer, s, inst)),
        Err(e) => {
            buffer.destroy(ctx);
            inst.destroy(ctx);
            Err(e)
        }
    }
}

/// A TLAS instance as the 64 bytes the build reads.
type InstanceBytes = [u32; 16];
const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() == 64);

fn instance_bytes(l: &[vk::AccelerationStructureInstanceKHR]) -> &[InstanceBytes] {
    // 64 bytes with no padding, aligned to 8
    unsafe { std::slice::from_raw_parts(l.as_ptr() as *const InstanceBytes, l.len()) }
}

/// A slot of the TLAS with no instance in it: an inactive one (VkAccelerationStructureInstanceKHR, reference 0), which
/// keeps the instances after it at their indices.
pub fn no_instance(slot: u32) -> vk::AccelerationStructureInstanceKHR {
    let mut matrix = [0.0f32; 12];
    (matrix[0], matrix[5], matrix[10]) = (1.0, 1.0, 1.0);
    vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix },
        instance_custom_index_and_mask: vk::Packed24_8::new(slot & 0x00FF_FFFF, 0),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR { device_handle: 0 },
    }
}

/// How many instances a new TLAS of `count` has room for: an eighth more, so items added one by one build in place.
pub fn tlas_room(count: u32) -> u32 {
    count + (count / 8).max(64)
}

pub struct Tlas {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: GpuBuffer,
    pub inst_buf: GpuBuffer,
    pub scratch_buf: GpuBuffer,
    /// How many instances it was last built with.
    pub capacity: u32,
    /// How many its buffers have room for.
    room: u32,
    /// What inst_buf holds (empty: unknown, the next build writes all of it).
    held: Vec<InstanceBytes>,
}

impl Tlas {
    const FLAGS: vk::BuildAccelerationStructureFlagsKHR = vk::BuildAccelerationStructureFlagsKHR::from_raw(
        vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw()
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE.as_raw(),
    );

    /// A TLAS over `instances`: `kept`'s buffers built again where they have the room, only the instances that differ
    /// written, else new ones. An instance added or taken out needs a build: an update may change neither their number
    /// nor whether one is active (Vulkan spec, Acceleration Structure Update Rules). The caller has waited for whatever
    /// traces `kept`.
    pub fn build(ctx: &VkContext, kept: Option<Self>, instances: &[vk::AccelerationStructureInstanceKHR]) -> Result<Self, String> {
        let count = instances.len() as u32;
        let mut t = match kept {
            Some(t) if t.takes(count) => t,
            other => {
                if let Some(old) = other {
                    old.destroy(ctx);
                }
                // the exact size where the card hasn't the room
                Self::with_room(ctx, tlas_room(count)).or_else(|_| Self::with_room(ctx, count))?
            }
        };
        match t.bring(ctx, instances, vk::BuildAccelerationStructureModeKHR::BUILD, false) {
            Ok(()) => Ok(t),
            Err(e) => {
                t.destroy(ctx);
                Err(e)
            }
        }
    }

    /// Whether a build of `count` instances goes into the buffers it has, its handle kept.
    pub fn takes(&self, count: u32) -> bool {
        count <= self.room && (self.room <= 4096 || count >= self.room / 4)
    }

    /// The buffers for `room` instances, nothing built in them.
    fn with_room(ctx: &VkContext, room: u32) -> Result<Self, String> {
        let inst_buf = GpuBuffer::new(
            ctx,
            room.max(1) as u64 * 64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: inst_buf.device_address });
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: inst_data })];
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(Self::FLAGS)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_struct.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &[room],
                &mut sizes,
            );
        }
        let (buffer, scratch_buf, inst_buf) = tlas_buffers(ctx, &sizes, inst_buf)?;
        let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.buffer)
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL);
        match structure_in(ctx, buffer, &as_ci, "TLAS") {
            Ok((handle, buffer)) => {
                Ok(Self { handle, buffer, inst_buf, scratch_buf, capacity: 0, room, held: Vec::new() })
            }
            Err(e) => {
                scratch_buf.destroy(ctx);
                inst_buf.destroy(ctx);
                Err(e)
            }
        }
    }

    /// The TLAS brought in place to instances that moved, or whose BLASes were refitted, their number unchanged: queued
    /// ahead of the next frame, waited for by nobody (`VkContext::submit_ahead`). The frame before it has done tracing the
    /// structure by the barrier in front, so there is never a second one to keep.
    /// Standard: Unreal and Falcor build the TLAS on the frame's own queue, before the frame's rays.
    pub fn refit(&mut self, ctx: &VkContext, instances: &[vk::AccelerationStructureInstanceKHR]) -> Result<(), String> {
        if instances.len() as u32 != self.capacity {
            return Err("TLAS capacity mismatch for refit".into());
        }
        self.bring(ctx, instances, vk::BuildAccelerationStructureModeKHR::UPDATE, true)
    }

    /// Whether what inst_buf holds is known (`refit_at` goes by it).
    pub fn known(&self) -> bool {
        self.held.len() == self.capacity as usize
    }

    /// `refit` to the instances that may have changed alone, each list at its first index; `count`: of all there are.
    pub fn refit_at(
        &mut self,
        ctx: &VkContext,
        some: &[(u32, Vec<vk::AccelerationStructureInstanceKHR>)],
        count: u32,
    ) -> Result<(), String> {
        if count != self.capacity || !self.known() || some.iter().any(|(at, l)| *at as usize + l.len() > self.held.len()) {
            return Err("TLAS capacity mismatch for refit".into());
        }
        let mut held = std::mem::take(&mut self.held);
        let mut runs: Vec<(usize, &[InstanceBytes])> = Vec::new();
        for (first, l) in some {
            let (first, now) = (*first as usize, instance_bytes(l));
            let differ = crate::mem::changed_runs(&held[first..first + now.len()], now);
            runs.extend(differ.into_iter().map(|(at, n)| (first + at, &now[at..at + n])));
        }
        self.write_and_build(ctx, &runs, count, vk::BuildAccelerationStructureModeKHR::UPDATE, true)?;
        for (at, l) in runs {
            held[at..at + l.len()].copy_from_slice(l);
        }
        self.held = held;
        Ok(())
    }

    /// Brings inst_buf to `instances`, writing the ones that differ, and builds (or updates) the structure from it.
    fn bring(
        &mut self,
        ctx: &VkContext,
        instances: &[vk::AccelerationStructureInstanceKHR],
        mode: vk::BuildAccelerationStructureModeKHR,
        queued: bool,
    ) -> Result<(), String> {
        let now = instance_bytes(instances);
        let runs: Vec<_> = crate::mem::changed_runs(&self.held, now).into_iter().map(|(at, n)| (at, &now[at..at + n])).collect();
        self.write_and_build(ctx, &runs, instances.len() as u32, mode, queued)?;
        self.held = now.to_vec();
        Ok(())
    }

    /// Writes `runs` (each at its first instance) into inst_buf and builds, or updates, the structure of its first `count`:
    /// one submit, `queued` ahead of the next frame or waited for. What inst_buf holds is for the caller to say after it.
    fn write_and_build(
        &mut self,
        ctx: &VkContext,
        runs: &[(usize, &[InstanceBytes])],
        count: u32,
        mode: vk::BuildAccelerationStructureModeKHR,
        queued: bool,
    ) -> Result<(), String> {
        let mut bytes: Vec<u8> = Vec::new();
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for (at, run) in runs {
            let run: &[u8] = bytemuck::cast_slice(run);
            regions.push(vk::BufferCopy { src_offset: bytes.len() as u64, dst_offset: *at as u64 * 64, size: run.len() as u64 });
            bytes.extend_from_slice(run);
        }
        let staging = if regions.is_empty() {
            None
        } else {
            let s = GpuBuffer::new(
                ctx,
                bytes.len() as vk::DeviceSize,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                false,
            )?;
            s.write_mapped(&bytes);
            Some(s)
        };
        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: self.inst_buf.device_address });
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: inst_data })];
        let scratch_addr = (self.scratch_buf.device_address + 255) & !255;
        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(Self::FLAGS)
            .mode(mode)
            .dst_acceleration_structure(self.handle)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
        if mode == vk::BuildAccelerationStructureModeKHR::UPDATE {
            build_info = build_info.src_acceleration_structure(self.handle);
        }
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        // unknown until the copy is done
        self.held.clear();
        let from = staging.as_ref().map(|s| s.buffer);
        let record = |cmd: vk::CommandBuffer| unsafe {
            if queued {
                // the frames before have traced it, and the BLASes under it are refitted
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(
                        vk::AccessFlags2::TRANSFER_WRITE
                            | vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
                    )];
                ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            }
            if let Some(from) = from {
                ctx.device.cmd_copy_buffer(cmd, from, self.inst_buf.buffer, &regions);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            ctx.accel_struct.cmd_build_acceleration_structures(cmd, &[build_info], &[&range]);
            let traced = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
                .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&traced));
        };
        if queued {
            ctx.submit_ahead(staging, record)?;
        } else {
            let done = ctx.submit_one_shot(record);
            if let Some(s) = staging {
                s.destroy(ctx);
            }
            done?;
        }
        self.capacity = count;
        Ok(())
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.accel_struct.destroy_acceleration_structure(self.handle, None);
        }
        self.buffer.destroy(ctx);
        self.inst_buf.destroy(ctx);
        self.scratch_buf.destroy(ctx);
    }
}
