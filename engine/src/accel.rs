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
    /// True for a `VK_NV_ray_tracing_motion_blur` TLAS from [`Tlas::build_motion`]: its instance buffer holds
    /// 160-byte motion instances, so the plain [`Tlas::refit`] (64-byte instances) refuses it.
    pub motion: bool,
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
        match t.write_and_build(ctx, instances, vk::BuildAccelerationStructureModeKHR::BUILD, false) {
            Ok(()) => Ok(t),
            Err(e) => {
                t.destroy(ctx);
                Err(e)
            }
        }
    }

    /// Whether a build of `count` instances goes into the buffers it has, its handle kept.
    pub fn takes(&self, count: u32) -> bool {
        !self.motion && count <= self.room && (self.room <= 4096 || count >= self.room / 4)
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
                Ok(Self { handle, buffer, inst_buf, scratch_buf, capacity: 0, room, held: Vec::new(), motion: false })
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
        if self.motion {
            return Err("TLAS refit: motion TLAS needs Tlas::build_motion, not a static refit".into());
        }
        if instances.len() as u32 != self.capacity {
            return Err("TLAS capacity mismatch for refit".into());
        }
        self.write_and_build(ctx, instances, vk::BuildAccelerationStructureModeKHR::UPDATE, true)
    }

    /// Brings inst_buf to `instances`, writing the ones that differ, and builds (or updates) the structure from it: one
    /// submit, `queued` ahead of the next frame or waited for.
    fn write_and_build(
        &mut self,
        ctx: &VkContext,
        instances: &[vk::AccelerationStructureInstanceKHR],
        mode: vk::BuildAccelerationStructureModeKHR,
        queued: bool,
    ) -> Result<(), String> {
        let count = instances.len() as u32;
        let now = instance_bytes(instances);
        let mut bytes: Vec<u8> = Vec::new();
        let mut regions: Vec<vk::BufferCopy> = Vec::new();
        for (at, n) in crate::mem::changed_runs(&self.held, now) {
            let run: &[u8] = bytemuck::cast_slice(&now[at..at + n]);
            regions.push(vk::BufferCopy { src_offset: bytes.len() as u64, dst_offset: at as u64 * 64, size: run.len() as u64 });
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
        self.held = now.to_vec();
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

// ---------------------------------------------------------------------------------------------------------------
// M5-B §5 Continuous BVH motion blur (VK_NV_ray_tracing_motion_blur + software time-slice fallback)
//
// Standard: Cycles / Embree / OptiX interpolate instance motion per ray time by decomposing each key transform into
// scale, rotation quaternion and translation, slerping the rotation along the shortest arc and lerping scale and
// translation (Cycles `transform_motion_decompose`, Embree `RTC_GEOMETRY_TYPE_INSTANCE` quaternion motion,
// `VkSRTDataNV`). A plain matrix lerp shrinks a rotating object (a 90-degree turn is scaled by cos 45 = 0.707 at
// mid-shutter), so it is only used where it is exact: pure translation / scale motion (`MATRIX_MOTION`) or as the
// fallback for degenerate / sheared matrices that have no clean SRT form. Static instances stay ordinary `STATIC`
// instances so the motion BVH only pays for what actually moves.
//
// Conventions (all functions below):
// - A transform is a row-major 3x4 affine matrix, `m[row * 4 + col]`, object -> world, exactly the layout of
//   `VkTransformMatrixKHR` (rows 0..3 of the 4x4, last row implied (0, 0, 0, 1)).
// - Shutter time is normalised: `0.0` = shutter open (`t0`), `1.0` = shutter close (`t1`); values outside are clamped.
//   This matches the `time` argument of `traceRayMotionNV` / `TraceMotionRay`, which the hardware clamps to [0, 1].
// ---------------------------------------------------------------------------------------------------------------

use std::sync::atomic::{AtomicBool, Ordering};

/// One instance's object -> world transforms at shutter open (`t0`, time 0.0) and shutter close (`t1`, time 1.0),
/// each a row-major 3x4 matrix (`m[row * 4 + col]`, the `VkTransformMatrixKHR` layout).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionTransformPair {
    pub t0: [f32; 12],
    pub t1: [f32; 12],
}

impl MotionTransformPair {
    /// A non-moving pair (`t0 == t1 == m`).
    pub fn fixed(m: [f32; 12]) -> Self {
        Self { t0: m, t1: m }
    }
}

/// Default element tolerance for [`is_moving_transform`] when callers have no better scale: world units for the
/// translation column, unitless for the 3x3 part. 1e-6 is below f32 noise of a round-tripped transform near the
/// origin, so anything flagged as moving really moves.
pub const MOTION_EPS: f32 = 1e-6;

/// Rotation between `t0` and `t1` (radians, shortest arc) above which a moving instance is packed as `SRT_MOTION`
/// instead of `MATRIX_MOTION`. At 2 degrees a matrix lerp shrinks the object by at most 1 - cos(1 deg) = 0.015 %,
/// below one pixel on any realistic frame; beyond it the shrink becomes visible, so the quaternion form is used.
pub const SRT_ROTATION_THRESHOLD_RAD: f32 = 2.0 * std::f32::consts::PI / 180.0;

/// `VkAccelerationStructureMotionInstanceNV` is 152 bytes (8-byte header + 144-byte union) ...
const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureMotionInstanceNV>() == 152);
const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureMatrixMotionInstanceNV>() == 112);
const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureSRTMotionInstanceNV>() == 144);
const _: () = assert!(std::mem::size_of::<vk::SRTDataNV>() == 64);

/// ... but the VK_NV_ray_tracing_motion_blur instance array stride is fixed at 160 bytes (spec + NVIDIA's
/// vk_raytracing_tutorial `VkAccelerationStructureMotionInstanceNVPad`), 16-byte aligned. One element of the
/// instance buffer [`Tlas::build_motion`] uploads.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct MotionInstancePadded {
    pub inst: vk::AccelerationStructureMotionInstanceNV,
    pub _pad: u64,
}
const _: () = assert!(std::mem::size_of::<MotionInstancePadded>() == 160);
const _: () = assert!(std::mem::align_of::<MotionInstancePadded>() == 16);

impl MotionInstancePadded {
    pub fn new(inst: vk::AccelerationStructureMotionInstanceNV) -> Self {
        Self { inst, _pad: 0 }
    }
}

/// One TLAS instance with shutter motion, the input of [`pack_motion_instance`] / [`Tlas::build_motion`].
#[derive(Clone, Copy, Debug)]
pub struct MotionInstance {
    pub pair: MotionTransformPair,
    /// Low 24 bits used (`InstanceCustomIndex()` in shaders); higher bits are dropped like `Packed24_8::new`.
    pub custom_index: u32,
    /// 8-bit visibility mask ANDed with the ray's cull mask.
    pub mask: u8,
    /// Low 24 bits used: hit-group offset into the SBT.
    pub sbt_offset: u32,
    /// `VkGeometryInstanceFlagsKHR` (only the low 8 bits exist in the packed field).
    pub flags: vk::GeometryInstanceFlagsKHR,
    /// BLAS device address (`vkGetAccelerationStructureDeviceAddressKHR`).
    pub blas_address: vk::DeviceAddress,
}

/// True when any of the 12 elements differs by more than `eps` between `t0` and `t1`: the instance moves inside
/// the shutter interval. Static instances (false) keep the fast non-motion path (`STATIC` / ordinary instance).
/// Non-finite elements count as moving only if they differ bitwise (a NaN never compares equal, but the same NaN
/// pattern at both keys is no motion).
pub fn is_moving_transform(pair: &MotionTransformPair, eps: f32) -> bool {
    let eps = eps.max(0.0);
    pair.t0.iter().zip(pair.t1.iter()).any(|(a, b)| {
        if a.to_bits() == b.to_bits() {
            return false;
        }
        let d = (a - b).abs();
        !(d <= eps)
    })
}

/// Row-major 3x4 -> glam (column-major) affine Mat4 with last row (0, 0, 0, 1).
pub fn rows_to_mat4(m: &[f32; 12]) -> glam::Mat4 {
    glam::Mat4::from_cols_array(&[
        m[0], m[4], m[8], 0.0, //
        m[1], m[5], m[9], 0.0, //
        m[2], m[6], m[10], 0.0, //
        m[3], m[7], m[11], 1.0,
    ])
}

/// glam Mat4 -> row-major 3x4 (the 4x4's last row is dropped).
pub fn mat4_to_rows(m: &glam::Mat4) -> [f32; 12] {
    let c = m.to_cols_array_2d(); // c[col][row]
    [
        c[0][0], c[1][0], c[2][0], c[3][0], //
        c[0][1], c[1][1], c[2][1], c[3][1], //
        c[0][2], c[1][2], c[2][2], c[3][2],
    ]
}

/// Element-wise linear lerp of two row-major 3x4 matrices (exact for pure translation / scale motion).
pub fn lerp_rows(a: &[f32; 12], b: &[f32; 12], time: f32) -> [f32; 12] {
    let mut out = [0.0f32; 12];
    for i in 0..12 {
        out[i] = a[i] + (b[i] - a[i]) * time;
    }
    out
}

/// Clean scale / rotation / translation decomposition of an affine matrix, or None when the matrix is degenerate
/// (non-finite, zero / near-zero determinant or scale), not affine, or sheared (its SRT recomposition differs from
/// it by more than 1e-4 of its largest element) -- those matrices have no exact SRT form and must be lerped as
/// matrices. A negative determinant (mirror) is kept: glam folds it into a negative x scale.
pub fn try_decompose_srt(m: &glam::Mat4) -> Option<(glam::Vec3, glam::Quat, glam::Vec3)> {
    let arr = m.to_cols_array();
    if arr.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // Affine only: last row (0, 0, 0, 1).
    if arr[3] != 0.0 || arr[7] != 0.0 || arr[11] != 0.0 || arr[15] != 1.0 {
        return None;
    }
    let max_abs = arr.iter().fold(0.0f32, |acc, v| acc.max(v.abs())).max(1.0);
    let det = m.determinant();
    if !det.is_finite() || det.abs() <= 1e-12 * max_abs * max_abs * max_abs {
        return None;
    }
    let (s, r, t) = m.to_scale_rotation_translation();
    if !s.is_finite() || !r.is_finite() || !t.is_finite() {
        return None;
    }
    if s.abs().min_element() <= 1e-8 * max_abs {
        return None;
    }
    let r = r.normalize();
    let back = glam::Mat4::from_scale_rotation_translation(s, r, t);
    if !back.abs_diff_eq(*m, 1e-4 * max_abs) {
        return None; // shear / skew: no exact SRT form
    }
    Some((s, r, t))
}

/// Shortest-arc slerp: flips `q1` into `q0`'s hemisphere first (`q` and `-q` are the same rotation; slerping
/// across hemispheres would take the long way round), then normalises the result.
pub fn slerp_shortest(q0: glam::Quat, q1: glam::Quat, time: f32) -> glam::Quat {
    let q0 = q0.normalize();
    let mut q1 = q1.normalize();
    let mut d = q0.dot(q1);
    if d < 0.0 {
        q1 = -q1;
        d = -d;
    }
    // Exact std acos / sin (glam's slerp uses a polynomial acos); near-identical keys lerp to avoid 0 / 0.
    if d > 1.0 - 1e-6 {
        return q0.lerp(q1, time).normalize();
    }
    let theta = d.min(1.0).acos();
    let sin_theta = theta.sin();
    let w0 = ((1.0 - time) * theta).sin() / sin_theta;
    let w1 = (time * theta).sin() / sin_theta;
    (q0 * w0 + q1 * w1).normalize()
}

/// Shortest-arc rotation angle (radians, 0..=pi) between two unit quaternions.
pub fn quat_angle_between(q0: glam::Quat, q1: glam::Quat) -> f32 {
    let d = q0.dot(q1).abs().min(1.0);
    2.0 * d.acos()
}

/// Interpolates an instance transform at shutter time `time` (clamped to [0, 1]) the way `VkSRTDataNV`, Cycles and
/// Embree do: decompose both keys into scale / rotation quaternion / translation, slerp the rotation along the
/// shortest arc (hemisphere check), lerp scale and translation, recompose T * R * S. If either key is degenerate or
/// sheared ([`try_decompose_srt`] is None) it falls back to the element-wise matrix lerp. Returns row-major 3x4.
pub fn decompose_srt_lerp(t0: &glam::Mat4, t1: &glam::Mat4, time: f32) -> [f32; 12] {
    let time = if time.is_finite() { time.clamp(0.0, 1.0) } else { 0.0 };
    match (try_decompose_srt(t0), try_decompose_srt(t1)) {
        (Some((s0, r0, p0)), Some((s1, r1, p1))) => {
            let s = s0.lerp(s1, time);
            let r = slerp_shortest(r0, r1, time);
            let p = p0.lerp(p1, time);
            mat4_to_rows(&glam::Mat4::from_scale_rotation_translation(s, r, p))
        }
        _ => lerp_rows(&mat4_to_rows(t0), &mat4_to_rows(t1), time),
    }
}

/// `VkSRTDataNV` for a clean decomposition: no shear (`a = b = c = 0`), no pivot (`pv = 0`); the hardware applies
/// S, then R, then T, i.e. the same T * R * S as [`decompose_srt_lerp`].
pub fn srt_data(s: glam::Vec3, r: glam::Quat, t: glam::Vec3) -> vk::SRTDataNV {
    vk::SRTDataNV {
        sx: s.x,
        a: 0.0,
        b: 0.0,
        pvx: 0.0,
        sy: s.y,
        c: 0.0,
        pvy: 0.0,
        sz: s.z,
        pvz: 0.0,
        qx: r.x,
        qy: r.y,
        qz: r.z,
        qw: r.w,
        tx: t.x,
        ty: t.y,
        tz: t.z,
    }
}

/// Packs one instance into the 152-byte `VkAccelerationStructureMotionInstanceNV`:
/// - `STATIC` when `t0` and `t1` agree within [`MOTION_EPS`] (no motion cost for still objects; `t0` is used);
/// - `SRT_MOTION` when it rotates by more than [`SRT_ROTATION_THRESHOLD_RAD`] and both keys decompose cleanly
///   (rotation stays rigid through the shutter); the second quaternion is flipped into the first's hemisphere so
///   the hardware's interpolation takes the shortest arc;
/// - `MATRIX_MOTION` otherwise (translation / scale motion, small rotation, or sheared / degenerate keys).
pub fn pack_motion_instance(inst: &MotionInstance) -> vk::AccelerationStructureMotionInstanceNV {
    let index_mask = vk::Packed24_8::new(inst.custom_index & 0x00FF_FFFF, inst.mask);
    let sbt_flags = vk::Packed24_8::new(inst.sbt_offset & 0x00FF_FFFF, inst.flags.as_raw() as u8);
    let reference = vk::AccelerationStructureReferenceKHR { device_handle: inst.blas_address };
    let pair = &inst.pair;

    if !is_moving_transform(pair, MOTION_EPS) {
        return vk::AccelerationStructureMotionInstanceNV {
            ty: vk::AccelerationStructureMotionInstanceTypeNV::STATIC,
            flags: vk::AccelerationStructureMotionInstanceFlagsNV::empty(),
            data: vk::AccelerationStructureMotionInstanceDataNV {
                static_instance: vk::AccelerationStructureInstanceKHR {
                    transform: vk::TransformMatrixKHR { matrix: pair.t0 },
                    instance_custom_index_and_mask: index_mask,
                    instance_shader_binding_table_record_offset_and_flags: sbt_flags,
                    acceleration_structure_reference: reference,
                },
            },
        };
    }

    let m0 = rows_to_mat4(&pair.t0);
    let m1 = rows_to_mat4(&pair.t1);
    if let (Some((s0, r0, p0)), Some((s1, r1, p1))) = (try_decompose_srt(&m0), try_decompose_srt(&m1)) {
        if quat_angle_between(r0, r1) > SRT_ROTATION_THRESHOLD_RAD {
            let r1 = if r0.dot(r1) < 0.0 { -r1 } else { r1 };
            return vk::AccelerationStructureMotionInstanceNV {
                ty: vk::AccelerationStructureMotionInstanceTypeNV::SRT_MOTION,
                flags: vk::AccelerationStructureMotionInstanceFlagsNV::empty(),
                data: vk::AccelerationStructureMotionInstanceDataNV {
                    srt_motion_instance: vk::AccelerationStructureSRTMotionInstanceNV {
                        transform_t0: srt_data(s0, r0, p0),
                        transform_t1: srt_data(s1, r1, p1),
                        instance_custom_index_and_mask: index_mask,
                        instance_shader_binding_table_record_offset_and_flags: sbt_flags,
                        acceleration_structure_reference: reference,
                    },
                },
            };
        }
    }

    vk::AccelerationStructureMotionInstanceNV {
        ty: vk::AccelerationStructureMotionInstanceTypeNV::MATRIX_MOTION,
        flags: vk::AccelerationStructureMotionInstanceFlagsNV::empty(),
        data: vk::AccelerationStructureMotionInstanceDataNV {
            matrix_motion_instance: vk::AccelerationStructureMatrixMotionInstanceNV {
                transform_t0: vk::TransformMatrixKHR { matrix: pair.t0 },
                transform_t1: vk::TransformMatrixKHR { matrix: pair.t1 },
                instance_custom_index_and_mask: index_mask,
                instance_shader_binding_table_record_offset_and_flags: sbt_flags,
                acceleration_structure_reference: reference,
            },
        },
    }
}

/// Software time-slice fallback for GPUs without VK_NV_ray_tracing_motion_blur (AMD / Intel / pre-Ampere NVIDIA):
/// ordinary instances with every transform evaluated at shutter time `time` (clamped to [0, 1]), ready for
/// [`Tlas::build`] / [`Tlas::refit`] per slice. Each tuple is `(pair, custom_index, mask, flags, blas_address)`;
/// `flags` is the raw `VkGeometryInstanceFlagsKHR` byte, the SBT offset is 0 (as `renderer.rs` builds instances).
/// Exact keys at the ends: `time <= 0` returns `t0` bit-for-bit, `time >= 1` returns `t1`; static instances always
/// return `t0`; in between moving instances use [`decompose_srt_lerp`].
pub fn build_motion_tlas_instances_at_time(
    pairs: &[(MotionTransformPair, u32, u8, u8, vk::DeviceAddress)],
    time: f32,
) -> Vec<vk::AccelerationStructureInstanceKHR> {
    let time = if time.is_finite() { time.clamp(0.0, 1.0) } else { 0.0 };
    pairs
        .iter()
        .map(|&(ref pair, custom_index, mask, flags, blas_address)| {
            let matrix = if time <= 0.0 || !is_moving_transform(pair, MOTION_EPS) {
                pair.t0
            } else if time >= 1.0 {
                pair.t1
            } else {
                decompose_srt_lerp(&rows_to_mat4(&pair.t0), &rows_to_mat4(&pair.t1), time)
            };
            vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix },
                instance_custom_index_and_mask: vk::Packed24_8::new(custom_index & 0x00FF_FFFF, mask),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, flags),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas_address,
                },
            }
        })
        .collect()
}

/// Set by device creation once `VK_NV_ray_tracing_motion_blur` is in the enabled device extensions AND the
/// `rayTracingMotionBlur` feature is chained into `VkDeviceCreateInfo` (an extension that is merely available may
/// not be used). Until then [`Tlas::build_motion`] refuses and callers use the time-slice / refit fallback.
static MOTION_BLUR_DEVICE_ENABLED: AtomicBool = AtomicBool::new(false);

/// Called by the device-creation code after it enabled `VK_NV_ray_tracing_motion_blur` + `rayTracingMotionBlur`
/// (true), or when that device is destroyed (false).
pub fn set_motion_blur_device_enabled(enabled: bool) {
    MOTION_BLUR_DEVICE_ENABLED.store(enabled, Ordering::Release);
}

/// The physical device offers `VK_NV_ray_tracing_motion_blur` with the `rayTracingMotionBlur` feature (what the
/// device-creation code checks before enabling it).
pub fn device_supports_motion_blur(ctx: &VkContext) -> bool {
    let exts = unsafe { ctx.instance.enumerate_device_extension_properties(ctx.physical_device) }.unwrap_or_default();
    let has_ext = exts.iter().any(|e| {
        let name = unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) };
        name == vk::NV_RAY_TRACING_MOTION_BLUR_NAME
    });
    if !has_ext {
        return false;
    }
    let mut mb = vk::PhysicalDeviceRayTracingMotionBlurFeaturesNV::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mb);
    unsafe { ctx.instance.get_physical_device_features2(ctx.physical_device, &mut f2) };
    mb.ray_tracing_motion_blur != 0
}

/// Motion TLAS builds may be used on this context: hardware RT, the extension enabled at device creation, and the
/// physical device really supports it.
pub fn motion_blur_enabled(ctx: &VkContext) -> bool {
    ctx.supports_rt && MOTION_BLUR_DEVICE_ENABLED.load(Ordering::Acquire) && device_supports_motion_blur(ctx)
}

impl Tlas {
    /// Builds a `VK_NV_ray_tracing_motion_blur` TLAS (one pass renders the whole shutter: rays carry a time and the
    /// hardware interpolates each moving instance). Instances are packed with [`pack_motion_instance`] (static ones
    /// as `STATIC`) into the 160-byte-stride array; `flags` is OR-ed with `MOTION_NV` (pass e.g.
    /// `PREFER_FAST_TRACE`). Returns `Err("VK_NV_ray_tracing_motion_blur not enabled")` when the context cannot use
    /// the extension, so callers fall back to [`build_motion_tlas_instances_at_time`] slices or [`Tlas::refit`].
    /// The returned TLAS has `motion = true`; rebuild it (not [`Tlas::refit`]) when transforms change.
    /// Not used by the renderer: its kernels trace with ray queries, which take no ray time under this extension
    /// (only traceRayMotionNV in a ray-tracing pipeline does), so renderer.rs renders motion blur as time slices.
    pub fn build_motion(
        ctx: &VkContext,
        motion_instances: &[MotionInstance],
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> Result<Self, String> {
        if !motion_blur_enabled(ctx) {
            return Err("VK_NV_ray_tracing_motion_blur not enabled".into());
        }
        if motion_instances.is_empty() {
            return Err("Tlas::build_motion: no instances".into());
        }
        let packed: Vec<MotionInstancePadded> = motion_instances
            .iter()
            .map(|i| MotionInstancePadded::new(pack_motion_instance(i)))
            .collect();
        let count = packed.len() as u32;
        let bytes = unsafe {
            std::slice::from_raw_parts(packed.as_ptr() as *const u8, std::mem::size_of_val(packed.as_slice()))
        };
        let inst_buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytes,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;

        let inst_data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_buf.device_address,
            });
        let geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: inst_data })];

        let build_flags = flags | vk::BuildAccelerationStructureFlagsKHR::MOTION_NV;
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(build_flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);

        let prim_counts = [count];
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ctx.accel_struct.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut sizes,
            );
        }

        let (buffer, scratch_buf, inst_buf) = tlas_buffers(ctx, &sizes, inst_buf)?;

        let mut motion_info = vk::AccelerationStructureMotionInfoNV::default().max_instances(count);
        let as_ci = vk::AccelerationStructureCreateInfoKHR::default()
            .create_flags(vk::AccelerationStructureCreateFlagsKHR::MOTION_NV)
            .buffer(buffer.buffer)
            .size(sizes.acceleration_structure_size)
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .push_next(&mut motion_info);
        let (handle, buffer) = match structure_in(ctx, buffer, &as_ci, "motion TLAS") {
            Ok(b) => b,
            Err(e) => {
                scratch_buf.destroy(ctx);
                inst_buf.destroy(ctx);
                return Err(e);
            }
        };

        let scratch_addr = (scratch_buf.device_address + 255) & !255;
        let build_info_exec = build_info
            .dst_acceleration_structure(handle)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch_addr });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];

        let built = ctx.submit_one_shot(|cmd| unsafe {
            ctx.accel_struct
                .cmd_build_acceleration_structures(cmd, &[build_info_exec], &[&range]);
        });
        let made = Self { handle, buffer, inst_buf, scratch_buf, capacity: count, room: count, held: Vec::new(), motion: true };
        match built {
            Ok(()) => Ok(made),
            Err(e) => {
                made.destroy(ctx);
                Err(e)
            }
        }
    }
}
