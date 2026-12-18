//! HDRI dome importance table: O(1) alias sampling (Vose 1991, as PBRT-v4's AliasTable) over rows, then over the
//! chosen row's pixels, plus each pixel's sampling density for an O(1) `domePdf`. Replaces the 2D CDF whose two
//! binary searches cost ~log2(W) + log2(H) dependent buffer reads per dome sample.
//!
//! Layout (u32 words, read by `lights.slang` through binding 7), for a W x H equirect image:
//!   `[0, H)`                      marginal alias table over rows
//!   `[H + y*W, H + (y+1)*W)`      row y's conditional alias table over its columns
//!   `[H + H*W + y*W + x]`         f32 bits: pmf(pixel) * W * H / (2 pi^2)
//! An alias entry is `q | (alias << 16)`: bucket i keeps itself with probability q / 65535, else goes to `alias`.
//! The stored density is the pmf the QUANTISED table really samples (not the ideal weights), so estimator and pdf
//! agree exactly. Solid-angle pdf of a direction in pixel (x, y) = density / sin(theta).
//!
//! Weights: Rec.709 luminance, max over the pixel's 3 x 3 neighbourhood (the shader reads radiance bilinearly:
//! `bilinear_footprint_max`), floored at 1e-6 so no pixel is unreachable, x sin(theta at the row centre), theta
//! from the +Y zenith (row 0) to the nadir, as the old CDF.

const Q_ONE: u32 = 65535;

/// The largest width / height: alias indices are 16 bits.
pub const MAX_DIM: u32 = 65535;

/// One alias table of `weights` (any non-negative scale; all-zero = uniform). Returns the packed entries and the
/// pmf the packed (quantised) table samples.
fn build_alias(weights: &[f64]) -> (Vec<u32>, Vec<f64>) {
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    // scaled probabilities: mean 1
    let mut p: Vec<f64> = if total > 0.0 && total.is_finite() {
        weights.iter().map(|w| w * n as f64 / total).collect()
    } else {
        vec![1.0; n]
    };
    let mut prob = vec![1.0f64; n];
    let mut alias: Vec<u32> = (0..n as u32).collect();
    let mut small: Vec<usize> = Vec::with_capacity(n);
    let mut large: Vec<usize> = Vec::with_capacity(n);
    for (i, &pi) in p.iter().enumerate() {
        if pi < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }
    while !small.is_empty() && !large.is_empty() {
        let s = small.pop().unwrap_or(0);
        let l = large.pop().unwrap_or(0);
        prob[s] = p[s];
        alias[s] = l as u32;
        p[l] = (p[l] + p[s]) - 1.0;
        if p[l] < 1.0 {
            small.push(l);
        } else {
            large.push(l);
        }
    }
    // leftovers (rounding): keep themselves
    for i in large.into_iter().chain(small) {
        prob[i] = 1.0;
        alias[i] = i as u32;
    }
    let mut packed = vec![0u32; n];
    let mut pmf = vec![0.0f64; n];
    let inv_n = 1.0 / n as f64;
    for i in 0..n {
        let mut q = (prob[i].clamp(0.0, 1.0) * Q_ONE as f64).round() as u32;
        if alias[i] as usize == i {
            q = Q_ONE;
        }
        packed[i] = q | (alias[i] << 16);
        let keep = q as f64 / Q_ONE as f64;
        pmf[i] += keep * inv_n;
        pmf[alias[i] as usize] += (1.0 - keep) * inv_n;
    }
    (packed, pmf)
}

/// Bump whenever `build_dome_alias` changes what it writes: every dome table in the disk cache becomes a miss.
pub const TABLE_VERSION: u32 = 1;

/// The table's length in u32 words for a W x H image.
pub fn table_len(width: u32, height: u32) -> usize {
    let (w, h) = (width as usize, height as usize);
    h + 2 * h * w
}

/// Images below this many pixels are built on the calling thread: spawning costs more.
const PAR_MIN_PIXELS: usize = 1 << 16;

/// How many threads to spread `rows` rows of `w` pixels over (1 = the calling thread).
fn threads_for(rows: usize, w: usize) -> usize {
    if rows * w < PAR_MIN_PIXELS {
        1
    } else {
        crate::tex_cache::worker_threads().min(rows).max(1)
    }
}

/// Runs `f(first_row, rows)` over runs of whole rows of `dst` (`row_len` elements a row), the runs spread over
/// `threads` threads (inline when 1). Each row is handed to exactly one call, so the result is the same as one loop.
fn par_rows1<A: Send, F>(dst: &mut [A], row_len: usize, rows: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [A]) + Sync,
{
    if threads <= 1 || rows <= 1 {
        f(0, dst);
        return;
    }
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, run) in dst.chunks_mut(per * row_len.max(1)).enumerate() {
            let f = &f;
            s.spawn(move || f(ci * per, run));
        }
    });
}

/// [`par_rows1`] over two outputs at once, `a`'s and `b`'s rows of the same index in the same run.
/// Runs `f(first_row, a_rows, b_rows)` over runs of whole rows of `a` (`a_row` elements a row) and `b` (`b_row`
/// elements a row), the runs spread over `threads` threads (inline when 1). Each row is handed to exactly one call,
/// so the result is the same as one plain loop.
fn par_rows2<A: Send, B: Send, F>(a: &mut [A], a_row: usize, b: &mut [B], b_row: usize, rows: usize, threads: usize, f: F)
where
    F: Fn(usize, &mut [A], &mut [B]) + Sync,
{
    if threads <= 1 || rows <= 1 {
        f(0, a, b);
        return;
    }
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, (ac, bc)) in a.chunks_mut(per * a_row.max(1)).zip(b.chunks_mut(per * b_row.max(1))).enumerate() {
            let f = &f;
            s.spawn(move || f(ci * per, ac, bc));
        }
    });
}

/// The dome table for a W x H RGBA32F equirect image (layout above). Rows are spread over up to 8 CPU threads
/// (tex_cache::worker_threads); the table is identical to a one-thread build.
pub fn build_dome_alias(width: u32, height: u32, rgba32f: &[f32]) -> Result<Vec<u32>, String> {
    build_dome_alias_on(width, height, rgba32f, threads_for(height as usize, width as usize))
}

/// [`build_dome_alias`] on `threads` threads (1 = the calling thread only).
fn build_dome_alias_on(width: u32, height: u32, rgba32f: &[f32], threads: usize) -> Result<Vec<u32>, String> {
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!("dome HDRI {width}x{height}: each side must be 1..={MAX_DIM} pixels"));
    }
    let w = width as usize;
    let h = height as usize;
    if rgba32f.len() < w * h * 4 {
        return Err(format!("dome HDRI {width}x{height}: {} floats, need {}", rgba32f.len(), w * h * 4));
    }
    let mut lum = vec![0.0f64; w * h];
    par_rows1(&mut lum, w, h, threads, |y0, rows| {
        let base = y0 * w;
        for (j, l) in rows.iter_mut().enumerate() {
            let i = (base + j) * 4;
            let r = finite_nonneg(rgba32f[i]);
            let g = finite_nonneg(rgba32f[i + 1]);
            let b = finite_nonneg(rgba32f[i + 2]);
            *l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
    });
    let lum = bilinear_footprint_max(w, h, &lum, threads);
    let mut out = vec![0u32; table_len(width, height)];
    let mut row_weights = vec![0.0f64; h];
    let mut cond_pmf = vec![0.0f64; h * w];
    {
        // each row's conditional table + pmf + total weight, rows in parallel
        let (_, cond) = out.split_at_mut(h);
        let cond = &mut cond[..h * w];
        // (packed row, pmf row) pairs travel together: zip the two w-wide outputs into one run per thread
        let mut rows: Vec<(&mut [u32], &mut [f64])> = cond.chunks_mut(w).zip(cond_pmf.chunks_mut(w)).collect();
        par_rows2(&mut rows, 1, &mut row_weights, 1, h, threads, |y0, run, weights| {
            let mut row_w = vec![0.0f64; w];
            for (j, ((packed_row, pmf_row), weight)) in run.iter_mut().zip(weights.iter_mut()).enumerate() {
                let y = y0 + j;
                let theta = ((y as f64) + 0.5) / (h as f64) * std::f64::consts::PI;
                let sin_t = theta.sin().max(1e-6);
                for x in 0..w {
                    row_w[x] = lum[y * w + x].max(1e-6) * sin_t;
                }
                *weight = row_w.iter().sum();
                let (packed, pmf) = build_alias(&row_w);
                packed_row.copy_from_slice(&packed);
                pmf_row.copy_from_slice(&pmf);
            }
        });
    }
    let (packed, row_pmf) = build_alias(&row_weights);
    out[..h].copy_from_slice(&packed);
    let scale = (w * h) as f64 / (2.0 * std::f64::consts::PI * std::f64::consts::PI);
    let dens_off = h + h * w;
    par_rows1(&mut out[dens_off..], w, h, threads, |y0, run| {
        for (j, dens_row) in run.chunks_mut(w).enumerate() {
            let y = y0 + j;
            for (x, d) in dens_row.iter_mut().enumerate() {
                *d = ((row_pmf[y] * cond_pmf[y * w + x] * scale) as f32).to_bits();
            }
        }
    });
    Ok(out)
}

// --- Disk cache: a dome image and its table by file stamp (tex_cache.rs folder, size cap and eviction) ---
//
// One chain file of two "levels": the image's RGBA32F pixels (little-endian, 16 bytes a pixel, rows as the host
// uploads them) then its table (u32 words, little-endian). Its TexKey: content = hash of the pixel bytes, the image
// size, format R32G32B32A32_SFLOAT, kind CACHE_KIND_BASE | TABLE_VERSION << 16. Found by a stamp alias (canonical
// path, file size, write time, host decoder version) with flags CACHE_STAMP_FLAGS | TABLE_VERSION, kept apart from
// a texture entry of the same file. A warm cold start reads the file instead of decoding the HDRI and building the
// table (2-4 s at 4K).

/// `vk::Format::R32G32B32A32_SFLOAT`: the dome texture's format (the cached pixels).
const CACHE_FORMAT: i32 = 109;
const CACHE_KIND_BASE: u32 = 0x100;
/// Stamp flags of a dome entry (never a texture's RT_TEX_* flags).
const CACHE_STAMP_FLAGS: u32 = 0x4000_0000;
/// An entry bigger than this share of the cache's cap is never written (an 8K dome is ~780 MB).
const CACHE_MAX_SHARE: u64 = 2;

fn cache_kind() -> u32 {
    CACHE_KIND_BASE | (TABLE_VERSION << 16)
}

/// A dome read back from the disk cache: the arguments of renderer `set_dome_hdri_with_table`.
pub struct CachedDome {
    pub width: u32,
    pub height: u32,
    /// RGBA32F, little-endian.
    pub pixels: Vec<u8>,
    /// The table, u32 little-endian words.
    pub table: Vec<u8>,
}

/// The stamp key of a dome image file (see the cache notes above).
pub fn cache_stamp_key(path: &str, size: u64, mtime: i64, host_version: u32) -> u128 {
    crate::tex_cache::TexStamp {
        path: path.to_owned(),
        size,
        mtime,
        host_version,
        flags: CACHE_STAMP_FLAGS | TABLE_VERSION,
    }
    .key(false)
}

fn cache_key_fits(key: &crate::tex_cache::TexKey) -> bool {
    key.format == CACHE_FORMAT
        && key.kind == cache_kind()
        && (1..=MAX_DIM).contains(&key.width)
        && (1..=MAX_DIM).contains(&key.height)
}

/// Whether [`cache_load`] would likely hit (reads only the tiny alias file).
pub fn cache_probe(cache: &crate::tex_cache::TexCache, stamp: u128) -> bool {
    cache.probe_stamp(stamp).is_some_and(|k| cache_key_fits(&k))
}

/// The cached dome of `stamp`, or None (cache off, no entry, an entry of another table version / shape, a file
/// that doesn't check out).
pub fn cache_load(cache: &crate::tex_cache::TexCache, stamp: u128) -> Option<CachedDome> {
    // the alias first: a 200 MB chain is read only when it is a dome of this table version
    if !cache_key_fits(&cache.alias_key(stamp)?) {
        return None;
    }
    let (key, chain) = cache.load_by_stamp(stamp)?;
    if !cache_key_fits(&key) || chain.levels.len() != 2 {
        return None;
    }
    let (w, h) = (key.width, key.height);
    if chain.levels[0].len() != (w as usize) * (h as usize) * 16 || chain.levels[1].len() != table_len(w, h) * 4 {
        return None;
    }
    let mut levels = chain.levels.into_iter();
    let pixels = levels.next()?;
    let table = levels.next()?;
    Some(CachedDome { width: w, height: h, pixels, table })
}

/// Writes the dome (`pixels` RGBA32F bytes and its `table` bytes, as [`CachedDome`]) under `stamp`: the chain, then
/// the alias naming it. Off, or too big for the cap: does nothing.
pub fn cache_store(
    cache: &crate::tex_cache::TexCache,
    stamp: u128,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    table: Vec<u8>,
) -> Result<(), String> {
    if !cache.enabled() || (pixels.len() + table.len()) as u64 > cache.cap_bytes / CACHE_MAX_SHARE {
        return Ok(());
    }
    let key = crate::tex_cache::TexKey::new(&pixels, width, height, CACHE_FORMAT, cache_kind());
    cache.store(&key, &crate::tex_cache::CachedLevels { levels: vec![pixels, table], coverage: None })?;
    cache.store_alias(stamp, &key)
}

/// [`cache_store`] on a background thread (the render doesn't wait for the hash or the disk). Errors are logged.
pub fn cache_store_in_background(
    cache: &'static crate::tex_cache::TexCache,
    stamp: u128,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    table: Vec<u8>,
) {
    if !cache.enabled() {
        return;
    }
    let spawned = std::thread::Builder::new().name("rt-dome-cache".into()).spawn(move || {
        if let Err(e) = cache_store(cache, stamp, width, height, pixels, table) {
            eprintln!("[rostrum-rt] dome cache: {e}");
        }
    });
    if let Err(e) = spawned {
        eprintln!("[rostrum-rt] dome cache: no writer thread: {e}");
    }
}

/// Largest side of a light texture's importance table (`rt_add_light_texture` box-filters bigger images down).
pub const LIGHT_TABLE_MAX_SIDE: u32 = 256;

/// Rec.709 luminance of an RGBA32F image box-filtered so neither side exceeds `max_side` (bottom row first, as the
/// texture was uploaded). Returns (width, height, luminance per pixel).
pub fn downsample_luminance(width: u32, height: u32, rgba32f: &[f32], max_side: u32) -> (u32, u32, Vec<f32>) {
    let (w, h) = (width.max(1) as usize, height.max(1) as usize);
    let fx = (width.div_ceil(max_side.max(1))).max(1) as usize;
    let fy = (height.div_ceil(max_side.max(1))).max(1) as usize;
    let (ow, oh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut out = vec![0.0f32; ow * oh];
    for oy in 0..oh {
        for ox in 0..ow {
            let (mut sum, mut n) = (0.0f64, 0usize);
            for y in oy * fy..((oy + 1) * fy).min(h) {
                for x in ox * fx..((ox + 1) * fx).min(w) {
                    let i = (y * w + x) * 4;
                    if i + 2 < rgba32f.len() {
                        sum += 0.2126 * finite_nonneg(rgba32f[i])
                            + 0.7152 * finite_nonneg(rgba32f[i + 1])
                            + 0.0722 * finite_nonneg(rgba32f[i + 2]);
                        n += 1;
                    }
                }
            }
            out[oy * ow + ox] = if n > 0 { (sum / n as f64) as f32 } else { 0.0 };
        }
    }
    (ow as u32, oh as u32, out)
}

/// Importance table of a textured rect / disk light (lights.slang `lightTexPick`), u32 words:
///   `[0]` W, `[1]` H, `[2, 2 + H)` marginal alias table over rows, `[2 + H + y*W ..]` row y's alias table over its
///   columns, `[2 + H + H*W + y*W + x]` f32 bits: pmf(pixel) * W * H (the area density over the unit square: 1 =
///   uniform). Weights = the pixel's luminance (floored at 1e-6); `disk` zeroes the pixels whose centre lies outside
///   the inscribed circle (a disk light's UV square), so a disk samples only its own area. Rows run bottom-up
///   (v = (y + 0.5) / H), as the uploaded texture.
pub fn build_light_alias(width: u32, height: u32, lum: &[f32], disk: bool) -> Result<Vec<u32>, String> {
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!("light texture {width}x{height}: each side must be 1..={MAX_DIM} pixels"));
    }
    let (w, h) = (width as usize, height as usize);
    if lum.len() < w * h {
        return Err(format!("light texture {width}x{height}: {} values, need {}", lum.len(), w * h));
    }
    let mut out = vec![0u32; 2 + h + 2 * h * w];
    out[0] = width;
    out[1] = height;
    let mut row_weights = vec![0.0f64; h];
    let mut cond_pmf = vec![0.0f64; h * w];
    let mut row_w = vec![0.0f64; w];
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64 * 2.0 - 1.0;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64 * 2.0 - 1.0;
            let inside = !disk || u * u + v * v <= 1.0;
            row_w[x] = if inside { finite_nonneg(lum[y * w + x]).max(1e-6) } else { 0.0 };
        }
        row_weights[y] = row_w.iter().sum();
        let (packed, pmf) = build_alias(&row_w);
        out[2 + h + y * w..2 + h + (y + 1) * w].copy_from_slice(&packed);
        cond_pmf[y * w..(y + 1) * w].copy_from_slice(&pmf);
    }
    let (packed, row_pmf) = build_alias(&row_weights);
    out[2..2 + h].copy_from_slice(&packed);
    let dens_off = 2 + h + h * w;
    let scale = (w * h) as f64;
    for y in 0..h {
        for x in 0..w {
            out[dens_off + y * w + x] = ((row_pmf[y] * cond_pmf[y * w + x] * scale) as f32).to_bits();
        }
    }
    Ok(out)
}

/// Each pixel's weight = the largest luminance in its 3 x 3 neighbourhood (columns wrap, rows clamp). The shader
/// reads the sampled direction's radiance BILINEARLY (evalDomeUv), so a point inside pixel p blends p with the
/// neighbours toward its corner; with p's own luminance as the weight, a dark pixel beside a bright one (the
/// horizon, a sun's rim) is picked rarely yet returns up to half the bright neighbour's radiance: radiance / pdf
/// spikes. The neighbourhood max bounds radiance / weight by 1 everywhere (PBRT-v4 likewise builds its dome
/// distribution from the filtered image, not the raw texels).
fn bilinear_footprint_max(w: usize, h: usize, lum: &[f64], threads: usize) -> Vec<f64> {
    let mut rows = vec![0.0f64; w * h];
    par_rows1(&mut rows, w, h, threads, |y0, run| {
        for (j, row) in run.chunks_mut(w).enumerate() {
            let y = y0 + j;
            for (x, v) in row.iter_mut().enumerate() {
                let l = lum[y * w + (x + w - 1) % w];
                let r = lum[y * w + (x + 1) % w];
                *v = lum[y * w + x].max(l).max(r);
            }
        }
    });
    let mut out = vec![0.0f64; w * h];
    let rows = &rows;
    par_rows1(&mut out, w, h, threads, |y0, run| {
        for (j, row) in run.chunks_mut(w).enumerate() {
            let y = y0 + j;
            let up = y.saturating_sub(1);
            let dn = (y + 1).min(h - 1);
            for (x, v) in row.iter_mut().enumerate() {
                *v = rows[y * w + x].max(rows[up * w + x]).max(rows[dn * w + x]);
            }
        }
    });
    out
}

fn finite_nonneg(v: f32) -> f64 {
    if v.is_finite() { v.max(0.0) as f64 } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn img(w: usize, h: usize, f: impl Fn(usize, usize) -> f32) -> Vec<f32> {
        let mut v = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let c = f(x, y);
                v[(y * w + x) * 4..(y * w + x) * 4 + 3].copy_from_slice(&[c, c, c]);
                v[(y * w + x) * 4 + 3] = 1.0;
            }
        }
        v
    }

    /// The shader's alias pick (lights.slang domeAliasPick) in f64.
    fn pick(tab: &[u32], off: usize, n: usize, u: f64) -> usize {
        let un = u * n as f64;
        let i = (un as usize).min(n - 1);
        let f = un - i as f64;
        let e = tab[off + i];
        let q = (e & 0xFFFF) as f64 / 65535.0;
        if f < q { i } else { (e >> 16) as usize }
    }

    #[test]
    fn alias_pmf_sums_to_one_and_matches_weights() {
        let w: Vec<f64> = (0..257).map(|i| ((i * 37 % 101) as f64).powi(2) + 0.5).collect();
        let (packed, pmf) = build_alias(&w);
        let total: f64 = w.iter().sum();
        assert!((pmf.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for i in 0..w.len() {
            // 16-bit probabilities: within a few quanta of 1/n
            assert!((pmf[i] - w[i] / total).abs() < 4.0 / (65535.0 * w.len() as f64), "bucket {i}");
            assert!(((packed[i] >> 16) as usize) < w.len());
        }
    }

    #[test]
    fn stratified_sampling_reproduces_the_stored_density() {
        let (w, h) = (16usize, 8usize);
        let im = img(w, h, |x, y| if x == 3 && y == 2 { 50.0 } else { 0.1 + (x + y) as f32 * 0.05 });
        let tab = build_dome_alias(w as u32, h as u32, &im).unwrap();
        let mut counts = vec![0u64; w * h];
        let n = 512usize;
        for a in 0..n {
            for b in 0..n {
                let uy = (a as f64 + 0.5) / n as f64;
                let ux = (b as f64 + 0.5) / n as f64;
                let y = pick(&tab, 0, h, uy);
                let x = pick(&tab, h + y * w, w, ux);
                counts[y * w + x] += 1;
            }
        }
        let scale = (w * h) as f64 / (2.0 * PI * PI);
        let total = (n * n) as f64;
        for i in 0..w * h {
            let dens = f32::from_bits(tab[h + h * w + i]) as f64;
            let pmf = dens / scale;
            let got = counts[i] as f64 / total;
            assert!((got - pmf).abs() < 0.004 + 0.02 * pmf, "pixel {i}: sampled {got} stored {pmf}");
        }
        let sum: f64 = (0..w * h).map(|i| f32::from_bits(tab[h + h * w + i]) as f64 / scale).sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn uniform_image_is_close_to_uniform_sphere() {
        let (w, h) = (64usize, 32usize);
        let tab = build_dome_alias(w as u32, h as u32, &img(w, h, |_, _| 1.0)).unwrap();
        // solid-angle pdf = density / sin(theta): 1/(4 pi) up to the row-centre sin approximation
        for y in [4usize, 16, 27] {
            let theta = (y as f64 + 0.5) / h as f64 * PI;
            let d = f32::from_bits(tab[h + h * w + y * w + 5]) as f64;
            let pdf = d / theta.sin();
            assert!((pdf * 4.0 * PI - 1.0).abs() < 0.01, "row {y}: {pdf}");
        }
    }

    #[test]
    fn black_and_non_finite_images_stay_valid() {
        let (w, h) = (8usize, 4usize);
        let mut im = img(w, h, |_, _| 0.0);
        im[0] = f32::NAN;
        im[5] = f32::INFINITY;
        let tab = build_dome_alias(w as u32, h as u32, &im).unwrap();
        let scale = (w * h) as f64 / (2.0 * PI * PI);
        let sum: f64 = (0..w * h).map(|i| f32::from_bits(tab[h + h * w + i]) as f64 / scale).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!((0..w * h).all(|i| f32::from_bits(tab[h + h * w + i]).is_finite()));
    }

    #[test]
    fn dark_pixel_beside_bright_one_is_weighted_for_its_bilinear_read() {
        // a sharp horizon: bright sky rows 0..4, dark ground rows 4..8. The shader reads radiance bilinearly, so the
        // first ground row returns up to half the sky's radiance: it must be sampled as the sky is, never 1/400 as often
        let (w, h) = (16usize, 8usize);
        let tab = build_dome_alias(w as u32, h as u32, &img(w, h, |_, y| if y < 4 { 4.0 } else { 0.01 })).unwrap();
        let dens = |x: usize, y: usize| f32::from_bits(tab[h + h * w + y * w + x]) as f64;
        let sin_row = |y: usize| ((y as f64 + 0.5) / h as f64 * PI).sin();
        for x in [0usize, 7, 15] {
            let sky = dens(x, 3) / sin_row(3);
            let ground_edge = dens(x, 4) / sin_row(4);
            assert!((ground_edge / sky - 1.0).abs() < 1e-3, "column {x}: {ground_edge} vs {sky}");
            // two rows below the horizon the bilinear read is pure ground again: sampled as ground
            assert!(dens(x, 6) / sin_row(6) < 0.01 * sky);
        }
        // a lone bright texel lifts its whole 3 x 3 footprint, columns wrapping round the seam
        let tab = build_dome_alias(w as u32, h as u32, &img(w, h, |x, y| if x == 0 && y == 3 { 50.0 } else { 0.1 })).unwrap();
        let dens = |x: usize, y: usize| f32::from_bits(tab[h + h * w + y * w + x]) as f64;
        let peak = dens(0, 3) / sin_row(3);
        for (x, y) in [(15usize, 2usize), (1, 4), (15, 3)] {
            assert!((dens(x, y) / sin_row(y) / peak - 1.0).abs() < 1e-3, "({x}, {y})");
        }
        assert!(dens(2, 3) / sin_row(3) < 0.01 * peak);
    }

    #[test]
    fn light_table_density_integrates_to_one_and_disk_masks_corners() {
        let (w, h) = (8usize, 8usize);
        let lum: Vec<f32> = (0..w * h).map(|i| if i == 27 { 40.0 } else { 1.0 }).collect();
        for disk in [false, true] {
            let tab = build_light_alias(w as u32, h as u32, &lum, disk).unwrap();
            assert_eq!((tab[0], tab[1]), (8, 8));
            let off = 2 + h + h * w;
            let mean: f64 = (0..w * h).map(|i| f32::from_bits(tab[off + i]) as f64).sum::<f64>() / (w * h) as f64;
            assert!((mean - 1.0).abs() < 1e-4, "disk={disk}: mean density {mean}");
            let corner = f32::from_bits(tab[off]) as f64;
            if disk {
                assert!(corner < 1e-9, "a disk's corner pixel is never sampled");
            } else {
                assert!(corner > 0.0);
            }
            assert!(f32::from_bits(tab[off + 27]) > f32::from_bits(tab[off + 28]));
        }
    }

    #[test]
    fn downsample_keeps_mean_luminance() {
        let im = img(600, 300, |x, _| if x < 300 { 1.0 } else { 3.0 });
        let (w, h, lum) = downsample_luminance(600, 300, &im, LIGHT_TABLE_MAX_SIDE);
        assert!(w <= LIGHT_TABLE_MAX_SIDE && h <= LIGHT_TABLE_MAX_SIDE);
        let mean: f32 = lum.iter().sum::<f32>() / lum.len() as f32;
        assert!((mean - 2.0).abs() < 0.05, "{mean}");
    }

    #[test]
    fn threaded_build_is_bit_identical_to_one_thread() {
        // big enough for threads_for to spread it; rows not a multiple of the thread count
        let (w, h) = (512usize, 263usize);
        let im = img(w, h, |x, y| ((x * 7 + y * 13) % 97) as f32 * 0.25 + if x == 300 && y == 40 { 900.0 } else { 0.0 });
        let one = build_dome_alias_on(w as u32, h as u32, &im, 1).unwrap();
        for t in [2usize, 3, 8] {
            assert_eq!(build_dome_alias_on(w as u32, h as u32, &im, t).unwrap(), one, "{t} threads");
        }
        assert_eq!(build_dome_alias(w as u32, h as u32, &im).unwrap(), one);
        assert_eq!(one.len(), table_len(w as u32, h as u32));
    }

    #[test]
    fn cache_round_trip_and_misses() {
        use crate::tex_cache::TexCache;
        let dir = std::env::temp_dir().join(format!("rostrum-rt-dome-cache-test-{}", std::process::id()));
        let cache = TexCache::at(Some(dir.clone()), 64 * 1024 * 1024);
        let (w, h) = (32u32, 16u32);
        let im = img(w as usize, h as usize, |x, y| (x + 2 * y) as f32 * 0.1);
        let table = build_dome_alias(w, h, &im).unwrap();
        let px: Vec<u8> = bytemuck::cast_slice::<f32, u8>(&im).to_vec();
        let tb: Vec<u8> = bytemuck::cast_slice::<u32, u8>(&table).to_vec();
        let stamp = cache_stamp_key("C:/hdri/sky.exr", 1234, 99, 1);
        assert!(!cache_probe(&cache, stamp));
        assert!(cache_load(&cache, stamp).is_none());
        cache_store(&cache, stamp, w, h, px.clone(), tb.clone()).unwrap();
        assert!(cache_probe(&cache, stamp));
        let got = cache_load(&cache, stamp).unwrap();
        assert_eq!((got.width, got.height), (w, h));
        assert_eq!(got.pixels, px);
        assert_eq!(got.table, tb);
        // the file changed (another write time / size / decoder): a miss
        assert!(cache_load(&cache, cache_stamp_key("C:/hdri/sky.exr", 1234, 100, 1)).is_none());
        assert!(cache_load(&cache, cache_stamp_key("C:/hdri/sky.exr", 1235, 99, 1)).is_none());
        assert!(cache_load(&cache, cache_stamp_key("C:/hdri/sky.exr", 1234, 99, 2)).is_none());
        // a texture stamp of the same file never finds the dome entry
        let tex_stamp = crate::tex_cache::TexStamp {
            path: "C:/hdri/sky.exr".into(),
            size: 1234,
            mtime: 99,
            host_version: 1,
            flags: 0,
        };
        assert_ne!(tex_stamp.key(false), stamp);
        // too big for its share of the cap: not written
        let small = TexCache::at(Some(dir.join("small")), 1024);
        let stamp2 = cache_stamp_key("C:/hdri/big.exr", 1, 1, 1);
        cache_store(&small, stamp2, w, h, px, tb).unwrap();
        assert!(cache_load(&small, stamp2).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn size_limits() {
        assert!(build_dome_alias(0, 4, &[]).is_err());
        assert!(build_dome_alias(MAX_DIM + 1, 1, &[]).is_err());
        assert!(build_dome_alias(4, 4, &[0.0; 8]).is_err());
        assert_eq!(build_dome_alias(3, 2, &[1.0; 24]).unwrap().len(), 2 + 2 * 6);
    }
}
