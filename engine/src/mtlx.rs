//! MaterialX and OpenPBR graphs, compiled for Luna (LUNA-NEXT rank 7).
//!
//! A USD material may author its surface as MaterialX (`outputs:mtlx:surface`): an OpenPBR Surface 1.1 or an
//! Autodesk Standard Surface, fed by stdlib pattern nodes (images, texture coordinates, math, mixes, noise, normal
//! maps …). Hydra hands Luna the network flattened (node graphs inlined), each node named by its MaterialX nodedef
//! (`ND_image_color3`, `ND_multiply_vector3FA`, `ND_open_pbr_surface_surfaceshader`).
//!
//! Luna has one material compiler: hydra/material.cpp's SvmCompiler, which turns a Cycles node graph into the SVM
//! program svm.slang runs. Before this, a MaterialX network was read as constants only (ReadOpenPbr: the surface's
//! values plus up to five directly-connected images), so a textured or procedural MaterialX graph collapsed to flat
//! colours. Here the graph is LOWERED to the Cycles nodes that compiler already takes, node for node:
//!   * the surface → `cycles_principled_bsdf` with OpenPBR 1.1's (or Standard Surface's) inputs mapped onto
//!     Principled's (base_weight folded into base_color, specular_weight → specular_ior_level, thin-film µm → nm,
//!     fuzz → sheen, geometry_* → alpha / thin_wall / normal / coat_normal / tangent …);
//!   * each stdlib node → its Cycles twin (image → image_texture, texcoord → texture_coordinate.uv, add / multiply …
//!     → math or vector_math, mix → mix, normalmap → normal_map, bump / heighttonormal → bump, noise → noise_texture
//!     rescaled to MaterialX's signed range, …), with small helper nodes where MaterialX and Cycles differ (a float
//!     promoted to a vector, a float mix as multiply_add, per-channel power …).
//! What has no Cycles twin is said in the notes (the material still draws: that input keeps its default).
//!
//! The graph crosses the FFI as lines of text (rt_mtlx_lower, lib.rs), both ways:
//!   `N <path> <identifier>`                        a node
//!   `P <path> <name> f <x>` / `v <x> <y> [z [w]]`  a value; `s <text…>` a string, `a <text…>` an asset path
//!   `R <src> <srcOutput> <dst> <dstInput>`         a connection
//!   `T <path>`                                     the surface terminal
//!   `W <text…>`                                    a note (output only)
//!   `U <x>`                                        scene units per centimetre (input; absent = 0.01, metres)
//!   `D <path> <name> <unit>`                       an input's authored distance unit (input; absent = spec default)
//! SdfPaths and socket names never hold spaces; a string runs to the end of its line.
//!
//! Units: OpenPBR gives its lengths (transmission_depth, subsurface_radius) in centimetres unless the input authors
//! a `unit` (e.g. `unit="meter"`), and Principled's (absorption_distance, subsurface_scale) are scene units. The Sync
//! sends `U` = 0.01 / the stage's metersPerUnit (UsdGeom; renderer setting rostrum:rt:meters_per_unit) and `D` for each
//! authored input unit (core sends `rostrum:rt:mtlx_units` because Hydra's material network drops attribute unit
//! metadata). Each length input multiplies by `unit_in_metres / metersPerUnit` (cm when no unit is authored; a wire
//! through a Math multiply). thin_film_thickness is micrometres by default, written in nanometres as Principled takes
//! it (or converted from an authored unit). Standard Surface's lengths are scene units unless an input authors `unit`.

use std::collections::{BTreeMap, HashMap};

/// A node input's authored value.
#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    F(f32),
    V(Vec<f32>),
    S(String),
    A(String),
}

impl Val {
    fn float(&self) -> Option<f32> {
        match self {
            Val::F(x) => Some(*x),
            Val::V(v) if !v.is_empty() => Some(v[0]),
            _ => None,
        }
    }
    fn vec3(&self) -> Option<[f32; 3]> {
        match self {
            Val::F(x) => Some([*x, *x, *x]),
            Val::V(v) if v.len() >= 3 => Some([v[0], v[1], v[2]]),
            Val::V(v) if v.len() == 2 => Some([v[0], v[1], 0.0]),
            _ => None,
        }
    }
    fn text(&self) -> Option<&str> {
        match self {
            Val::S(s) | Val::A(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    pub path: String,
    pub id: String,
    pub params: BTreeMap<String, Val>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rel {
    pub src: String,
    pub out: String,
    pub dst: String,
    pub input: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub rels: Vec<Rel>,
    pub terminal: String,
    pub notes: Vec<String>,
    /// Scene units per centimetre (`U`; None = 0.01, a scene in metres).
    pub cm_to_scene: Option<f32>,
    /// Per-input authored MaterialX unit (`D <path> <name> <unit>`, e.g. `"meter"`).
    pub units: BTreeMap<(String, String), String>,
}

fn fmt_f(x: f32) -> String {
    if x.is_finite() {
        format!("{x}")
    } else {
        "0".into()
    }
}

impl Graph {
    /// The graph from its lines (unknown or broken lines are skipped).
    pub fn parse(text: &str) -> Graph {
        let mut g = Graph::default();
        for line in text.lines() {
            let mut w = line.splitn(2, ' ');
            let (tag, rest) = (w.next().unwrap_or(""), w.next().unwrap_or(""));
            match tag {
                "N" => {
                    let mut p = rest.split_whitespace();
                    if let (Some(path), Some(id)) = (p.next(), p.next()) {
                        g.nodes.push(Node { path: path.into(), id: id.into(), params: BTreeMap::new() });
                    }
                }
                "P" => {
                    let mut p = rest.splitn(4, ' ');
                    let (path, name, kind, val) = (p.next(), p.next(), p.next(), p.next().unwrap_or(""));
                    let (Some(path), Some(name), Some(kind)) = (path, name, kind) else { continue };
                    let v = match kind {
                        "f" => val.trim().parse::<f32>().ok().map(Val::F),
                        "v" => {
                            let xs: Vec<f32> = val.split_whitespace().filter_map(|x| x.parse().ok()).collect();
                            (!xs.is_empty()).then_some(Val::V(xs))
                        }
                        "s" => Some(Val::S(val.to_string())),
                        "a" => Some(Val::A(val.to_string())),
                        _ => None,
                    };
                    if let (Some(v), Some(n)) = (v, g.nodes.iter_mut().find(|n| n.path == path)) {
                        n.params.insert(name.to_string(), v);
                    }
                }
                "R" => {
                    let p: Vec<&str> = rest.split_whitespace().collect();
                    if p.len() == 4 {
                        g.rels.push(Rel { src: p[0].into(), out: p[1].into(), dst: p[2].into(), input: p[3].into() });
                    }
                }
                "T" => g.terminal = rest.trim().to_string(),
                "W" => g.notes.push(rest.to_string()),
                "U" => g.cm_to_scene = rest.trim().parse::<f32>().ok().filter(|x| x.is_finite() && *x > 0.0),
                "D" => {
                    let mut p = rest.split_whitespace();
                    if let (Some(path), Some(name), Some(unit)) = (p.next(), p.next(), p.next()) {
                        g.units.insert((path.into(), name.into()), unit.into());
                    }
                }
                _ => {}
            }
        }
        g
    }

    /// The graph as lines (what parse reads back).
    pub fn write(&self) -> String {
        let mut s = String::new();
        for n in &self.nodes {
            s += &format!("N {} {}\n", n.path, n.id);
        }
        for n in &self.nodes {
            for (k, v) in &n.params {
                let val = match v {
                    Val::F(x) => format!("f {}", fmt_f(*x)),
                    Val::V(xs) => format!("v {}", xs.iter().map(|x| fmt_f(*x)).collect::<Vec<_>>().join(" ")),
                    Val::S(t) => format!("s {}", t.replace('\n', " ")),
                    Val::A(t) => format!("a {}", t.replace('\n', " ")),
                };
                s += &format!("P {} {} {}\n", n.path, k, val);
            }
        }
        for r in &self.rels {
            s += &format!("R {} {} {} {}\n", r.src, r.out, r.dst, r.input);
        }
        if !self.terminal.is_empty() {
            s += &format!("T {}\n", self.terminal);
        }
        for w in &self.notes {
            s += &format!("W {}\n", w.replace('\n', " "));
        }
        if let Some(u) = self.cm_to_scene {
            s += &format!("U {}\n", fmt_f(u));
        }
        for ((path, name), unit) in &self.units {
            s += &format!("D {path} {name} {unit}\n");
        }
        s
    }

    pub fn node(&self, path: &str) -> Option<&Node> {
        self.nodes.iter().find(|n| n.path == path)
    }

    fn input(&self, dst: &str, name: &str) -> Option<&Rel> {
        self.rels.iter().find(|r| r.dst == dst && r.input.eq_ignore_ascii_case(name))
    }

    fn input_unit(&self, path: &str, name: &str) -> Option<&str> {
        self.units
            .iter()
            .find(|((p, k), _)| p == path && k.eq_ignore_ascii_case(name))
            .map(|(_, u)| u.as_str())
    }
}

/// The MaterialX categories lowered here, longest first where one is another's prefix (`image` vs `tiledimage` never
/// clash: the category is matched as `ND_<category>_`).
const CATEGORIES: &[&str] = &[
    "open_pbr_surface",
    "standard_surface",
    "surfacematerial",
    "tiledimage",
    "image",
    "texcoord",
    "position",
    "normalmap",
    "normal",
    "tangent",
    "geomcolor",
    "geompropvalue",
    "constant",
    "dotproduct",
    "crossproduct",
    "magnitude",
    "normalize",
    "distance",
    "add",
    "subtract",
    "multiply",
    "divide",
    "modulo",
    "power",
    "min",
    "max",
    "absval",
    "floor",
    "ceil",
    "round",
    "sin",
    "cos",
    "tan",
    "sqrt",
    "sign",
    "exp",
    "ln",
    "clamp",
    "mix",
    "ifgreatereq",
    "ifgreater",
    "ifequal",
    "heighttonormal",
    "bump",
    "luminance",
    "convert",
    "extract",
    "separate2",
    "separate3",
    "separate4",
    "combine2",
    "combine3",
    "combine4",
    "hsvadjust",
    "remap",
    "smoothstep",
    "invert",
    "noise2d",
    "noise3d",
    "fractal3d",
    "cellnoise2d",
    "cellnoise3d",
    "worleynoise2d",
    "worleynoise3d",
    "ramplr",
    "ramptb",
    "splitlr",
    "splittb",
    "place2d",
    "checkerboard",
    "dot",
];

/// (category, output type) of a MaterialX nodedef name: `ND_multiply_vector3FA` → ("multiply", "vector3FA").
/// None: not a MaterialX nodedef this knows.
pub fn category(id: &str) -> Option<(&'static str, String)> {
    let rest = id.get(3..).filter(|_| id[..3].eq_ignore_ascii_case("nd_"))?;
    let mut best: Option<&'static str> = None;
    for c in CATEGORIES {
        let tail = rest.strip_prefix(c);
        let whole = tail.map_or(false, |t| t.is_empty() || t.starts_with('_'));
        if whole && best.map_or(true, |b| c.len() > b.len()) {
            best = Some(c);
        }
    }
    let c = best?;
    // `ND_normalmap`, `ND_surfacematerial`: no type suffix (a vector3 / a material)
    Some((c, rest[c.len()..].trim_start_matches('_').to_string()))
}

/// Whether a graph is MaterialX to lower: its surface is an OpenPBR or Standard Surface nodedef.
pub fn is_materialx(g: &Graph) -> bool {
    g.nodes.iter().any(|n| matches!(category(&n.id), Some(("open_pbr_surface" | "standard_surface", _))))
}

/// A MaterialX image colour space as the SVM compiler's words: `sRGB` (decoded) or `linear` (read as stored).
/// MaterialX names sRGB textures `srgb_texture` / `g22_rec709` / …, linear ones `lin_rec709`, `acescg`, `raw`.
pub fn image_colorspace(cs: &str) -> &'static str {
    let c = cs.to_ascii_lowercase();
    if c.contains("srgb") || c.starts_with("g22_") || c.starts_with("g18_") || c.contains("gamma") {
        "sRGB"
    } else {
        "linear"
    }
}

fn is_float(ty: &str) -> bool {
    ty.starts_with("float") || ty.starts_with("integer") || ty.starts_with("boolean")
}

/// Size of a MaterialX distance unit in metres (`None` = unknown unit name).
fn unit_in_metres(unit: &str) -> Option<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "nanometer" | "nanometre" | "nm" => Some(1e-9),
        "micrometer" | "micrometre" | "um" | "µm" | "μm" => Some(1e-6),
        "millimeter" | "millimetre" | "mm" => Some(1e-3),
        "centimeter" | "centimetre" | "cm" => Some(1e-2),
        "decimeter" | "decimetre" | "dm" => Some(1e-1),
        "meter" | "metre" | "m" => Some(1.0),
        "kilometer" | "kilometre" | "km" => Some(1e3),
        "inch" | "in" => Some(0.0254),
        "foot" | "ft" => Some(0.3048),
        "yard" | "yd" => Some(0.9144),
        "mile" | "mi" => Some(1609.344),
        _ => None,
    }
}

/// A port of the lowered graph: (node path, Cycles output name).
type Port = (String, String);

struct Lower<'a> {
    g: &'a Graph,
    out: Graph,
    /// (MaterialX node, its output) → the lowered port that carries it
    ports: HashMap<(String, String), Port>,
    /// MaterialX nodes lowered (or being lowered: a cycle stops there)
    seen: HashMap<String, bool>,
    helpers: usize,
}

impl<'a> Lower<'a> {
    fn add(&mut self, path: &str, id: &str) {
        self.out.nodes.push(Node { path: path.into(), id: id.into(), params: BTreeMap::new() });
    }
    fn set(&mut self, path: &str, name: &str, v: Val) {
        if let Some(n) = self.out.nodes.iter_mut().find(|n| n.path == path) {
            n.params.insert(name.into(), v);
        }
    }
    fn wire(&mut self, from: &Port, dst: &str, input: &str) {
        self.out.rels.push(Rel { src: from.0.clone(), out: from.1.clone(), dst: dst.into(), input: input.into() });
    }
    fn helper(&mut self, base: &str, id: &str) -> String {
        self.helpers += 1;
        let p = format!("{base}__lx{}", self.helpers);
        self.add(&p, id);
        p
    }
    fn note(&mut self, s: String) {
        if !self.out.notes.contains(&s) {
            self.out.notes.push(s);
        }
    }

    /// The lowered port feeding MaterialX input `name` of `node`, lowering what is upstream first.
    fn source(&mut self, node: &Node, name: &str) -> Option<Port> {
        let r = self.g.input(&node.path, name)?.clone();
        let src = self.g.node(&r.src)?.clone();
        self.lower_node(&src);
        let key = (src.path.clone(), r.out.to_ascii_lowercase());
        self.ports
            .get(&key)
            .or_else(|| self.ports.get(&(src.path.clone(), "out".to_string())))
            .or_else(|| self.ports.get(&(src.path.clone(), String::new())))
            .cloned()
    }

    fn value(node: &Node, name: &str) -> Option<Val> {
        node.params.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone())
    }

    /// MaterialX input `name` onto lowered input `to` of node `dst`: its wire, else its value, else `default`.
    fn pass(&mut self, node: &Node, name: &str, dst: &str, to: &str, default: Option<Val>) {
        if let Some(p) = self.source(node, name) {
            self.wire(&p, dst, to);
        } else if let Some(v) = Self::value(node, name).or(default) {
            self.set(dst, to, v);
        }
    }

    /// `name` as a vector port: a float wire promoted (combine x = y = z), a vector wire as it is; None when unwired.
    fn vec_source(&mut self, node: &Node, name: &str, float_in: bool) -> Option<Port> {
        let p = self.source(node, name)?;
        if !float_in {
            return Some(p);
        }
        let c = self.helper(&node.path, "cycles_combine_xyz");
        for k in ["x", "y", "z"] {
            self.wire(&p, &c, k);
        }
        Some((c, "vector".into()))
    }

    fn lower_node(&mut self, node: &Node) {
        if self.seen.contains_key(&node.path) {
            return;
        }
        self.seen.insert(node.path.clone(), true);
        let Some((cat, ty)) = category(&node.id) else {
            // Cycles / UsdPreviewSurface nodes inside a MaterialX network pass through untouched (their wires too)
            if node.id.to_ascii_lowercase().starts_with("cycles_") {
                self.out.nodes.push(node.clone());
                for r in self.g.rels.iter().filter(|r| r.dst == node.path).cloned().collect::<Vec<_>>() {
                    if let Some(src) = self.g.node(&r.src).cloned() {
                        self.lower_node(&src);
                        let p = self.ports.get(&(src.path.clone(), r.out.to_ascii_lowercase())).cloned();
                        if let Some(p) = p {
                            self.wire(&p, &node.path, &r.input);
                        }
                    }
                }
                self.ports.insert((node.path.clone(), String::new()), (node.path.clone(), String::new()));
                let outs: Vec<String> =
                    self.g.rels.iter().filter(|r| r.src == node.path).map(|r| r.out.to_ascii_lowercase()).collect();
                for o in outs {
                    self.ports.insert((node.path.clone(), o.clone()), (node.path.clone(), o));
                }
            } else {
                self.note(format!("{}: {} has no Luna twin; what it feeds keeps its default", node.path, node.id));
            }
            return;
        };
        let p = node.path.clone();
        let float = is_float(&ty);
        // the port every consumer reads, by MaterialX output name ("out" for single-output nodes)
        let out = |s: &mut Self, mx: &str, port: Port| {
            s.ports.insert((p.clone(), mx.to_string()), port);
        };
        match cat {
            "open_pbr_surface" | "standard_surface" => self.surface(node, cat == "standard_surface"),
            "surfacematerial" => {
                if let Some(src) = self.g.input(&p, "surfaceshader").and_then(|r| self.g.node(&r.src)).cloned() {
                    self.lower_node(&src);
                }
            }
            "image" | "tiledimage" => {
                self.add(&p, "cycles_image_texture");
                if let Some(f) = Self::value(node, "file") {
                    self.set(&p, "filename", Val::A(f.text().unwrap_or("").to_string()));
                }
                for k in ["colorspace:file", "colorspace"] {
                    if let Some(cs) = Self::value(node, k).and_then(|v| v.text().map(str::to_string)) {
                        self.set(&p, "colorspace", Val::S(image_colorspace(&cs).into()));
                        break;
                    }
                }
                let uv = self.source(node, "texcoord");
                if cat == "tiledimage" {
                    // uvtiling / uvoffset as a Mapping before the lookup (texture coordinates scaled, then moved)
                    let m = self.helper(&p, "cycles_mapping");
                    self.set(&m, "vector_type", Val::S("point".into()));
                    let t = Self::value(node, "uvtiling").and_then(|v| v.vec3()).unwrap_or([1.0, 1.0, 0.0]);
                    let o = Self::value(node, "uvoffset").and_then(|v| v.vec3()).unwrap_or([0.0, 0.0, 0.0]);
                    self.set(&m, "scale", Val::V(vec![t[0], t[1], 1.0]));
                    self.set(&m, "location", Val::V(vec![-o[0] * t[0], -o[1] * t[1], 0.0]));
                    let uv = uv.unwrap_or_else(|| {
                        let tc = self.helper(&p, "cycles_texture_coordinate");
                        (tc, "uv".into())
                    });
                    self.wire(&uv, &m, "vector");
                    self.wire(&(m, "vector".into()), &p, "vector");
                } else if let Some(uv) = uv {
                    self.wire(&uv, &p, "vector");
                }
                if float {
                    // a float image reads its first channel
                    let s = self.helper(&p, "cycles_separate_color");
                    self.wire(&(p.clone(), "color".into()), &s, "color");
                    out(self, "out", (s, "r".into()));
                } else {
                    out(self, "out", (p.clone(), "color".into()));
                }
                out(self, "outa", (p.clone(), "alpha".into()));
                for k in ["uaddressmode", "vaddressmode", "filtertype", "framerange", "frameoffset"] {
                    if Self::value(node, k).is_some() {
                        self.note(format!("{p}: image {k} is drawn as Luna's default (repeat, linear)"));
                    }
                }
            }
            "texcoord" => {
                self.add(&p, "cycles_texture_coordinate");
                out(self, "out", (p.clone(), "uv".into()));
            }
            "position" | "normal" | "tangent" => {
                self.add(&p, "cycles_texture_coordinate");
                let space = Self::value(node, "space").and_then(|v| v.text().map(str::to_string)).unwrap_or_default();
                let sock = match (cat, space.as_str()) {
                    ("position", "world") => "position",
                    ("position", _) => "object",
                    ("normal", _) => "normal",
                    _ => "tangent",
                };
                out(self, "out", (p.clone(), sock.into()));
            }
            "geomcolor" => {
                self.add(&p, "cycles_attribute");
                self.set(&p, "attribute", Val::S("displayColor".into()));
                out(self, "out", (p.clone(), "color".into()));
            }
            "geompropvalue" => {
                let name = Self::value(node, "geomprop")
                    .or_else(|| Self::value(node, "geomprop_name"))
                    .and_then(|v| v.text().map(str::to_string))
                    .unwrap_or_default();
                self.add(&p, "cycles_attribute");
                self.set(&p, "attribute", Val::S(name));
                out(self, "out", (p.clone(), if float { "fac" } else { "color" }.into()));
            }
            "constant" => {
                let v = Self::value(node, "value").unwrap_or(Val::F(0.0));
                if float {
                    self.add(&p, "cycles_value");
                    self.set(&p, "value", Val::F(v.float().unwrap_or(0.0)));
                    out(self, "out", (p.clone(), "value".into()));
                } else {
                    self.add(&p, "cycles_rgb");
                    let c = v.vec3().unwrap_or([0.0; 3]);
                    self.set(&p, "color", Val::V(c.to_vec()));
                    out(self, "out", (p.clone(), "color".into()));
                }
            }
            "add" | "subtract" | "multiply" | "divide" | "modulo" | "min" | "max" | "power" => {
                self.binary(node, cat, &ty, float);
            }
            "absval" | "floor" | "ceil" | "round" | "sin" | "cos" | "tan" | "sqrt" | "sign" | "exp" | "ln" => {
                self.unary(node, cat, float);
            }
            "dotproduct" | "crossproduct" | "magnitude" | "normalize" | "distance" => {
                self.add(&p, "cycles_vector_math");
                let (op, sock) = match cat {
                    "dotproduct" => ("dot_product", "value"),
                    "crossproduct" => ("cross_product", "vector"),
                    "magnitude" => ("length", "value"),
                    "normalize" => ("normalize", "vector"),
                    _ => ("distance", "value"),
                };
                self.set(&p, "math_type", Val::S(op.into()));
                self.pass(node, "in", &p, "vector1", None);
                self.pass(node, "in1", &p, "vector1", None);
                self.pass(node, "in2", &p, "vector2", None);
                out(self, "out", (p.clone(), sock.into()));
            }
            "clamp" => {
                if float {
                    self.add(&p, "cycles_clamp");
                    self.pass(node, "in", &p, "value", Some(Val::F(0.0)));
                    self.pass(node, "low", &p, "min", Some(Val::F(0.0)));
                    self.pass(node, "high", &p, "max", Some(Val::F(1.0)));
                    out(self, "out", (p.clone(), "result".into()));
                } else {
                    // max(min(in, high), low), each a vector math node
                    self.add(&p, "cycles_vector_math");
                    self.set(&p, "math_type", Val::S("minimum".into()));
                    self.pass(node, "in", &p, "vector1", None);
                    let hi_f = ty.ends_with("FA");
                    if let Some(h) = self.vec_source(node, "high", hi_f) {
                        self.wire(&h, &p, "vector2");
                    } else {
                        let h = Self::value(node, "high").and_then(|v| v.vec3()).unwrap_or([1.0; 3]);
                        self.set(&p, "vector2", Val::V(h.to_vec()));
                    }
                    let lo = self.helper(&p, "cycles_vector_math");
                    self.set(&lo, "math_type", Val::S("maximum".into()));
                    self.wire(&(p.clone(), "vector".into()), &lo, "vector1");
                    if let Some(l) = self.vec_source(node, "low", hi_f) {
                        self.wire(&l, &lo, "vector2");
                    } else {
                        let l = Self::value(node, "low").and_then(|v| v.vec3()).unwrap_or([0.0; 3]);
                        self.set(&lo, "vector2", Val::V(l.to_vec()));
                    }
                    out(self, "out", (lo, "vector".into()));
                }
            }
            "mix" => self.mix(node, float),
            "ifgreater" | "ifgreatereq" | "ifequal" => {
                // the test as a Math node (1 or 0), then a mix of in2 (false) and in1 (true) by it
                let t = self.helper(&p, "cycles_math");
                self.set(&t, "math_type", Val::S("greater_than".into()));
                self.pass(node, "value1", &t, "value1", Some(Val::F(1.0)));
                self.pass(node, "value2", &t, "value2", Some(Val::F(0.0)));
                if cat == "ifgreatereq" {
                    self.note(format!("{p}: ifgreatereq is drawn as ifgreater (equal values take in2)"));
                }
                if cat == "ifequal" {
                    self.note(format!("{p}: ifequal is drawn as greater-than (Luna's Math has no compare)"));
                }
                self.select(node, (t, "value".into()), "in1", "in2", float);
            }
            "normalmap" => {
                self.add(&p, "cycles_normal_map");
                self.pass(node, "in", &p, "color", None);
                self.pass(node, "scale", &p, "strength", Some(Val::F(1.0)));
                out(self, "out", (p.clone(), "normal".into()));
            }
            "bump" | "heighttonormal" => {
                self.add(&p, "cycles_bump");
                self.pass(node, if cat == "bump" { "height" } else { "in" }, &p, "height", None);
                // MaterialX scales the height; Cycles' distance is that scale, its strength the blend (1 = full)
                self.pass(node, "scale", &p, "distance", Some(Val::F(1.0)));
                self.set(&p, "strength", Val::F(1.0));
                self.pass(node, "normal", &p, "normal", None);
                out(self, "out", (p.clone(), "normal".into()));
            }
            "luminance" => {
                self.add(&p, "cycles_rgb_to_bw");
                self.pass(node, "in", &p, "color", None);
                out(self, "out", (p.clone(), "val".into()));
            }
            "convert" | "dot" => {
                // a float into a colour / vector: x = y = z; between colours and vectors: the same value
                let from_float = ty.starts_with("float") || ty.starts_with("integer") || ty.starts_with("boolean");
                if cat == "convert" && from_float && !ty.ends_with("_float") {
                    if let Some(c) = self.vec_source(node, "in", true) {
                        out(self, "out", c);
                    } else {
                        let v = Self::value(node, "in").and_then(|v| v.float()).unwrap_or(0.0);
                        self.add(&p, "cycles_rgb");
                        self.set(&p, "color", Val::V(vec![v, v, v]));
                        out(self, "out", (p.clone(), "color".into()));
                    }
                } else if let Some(s) = self.source(node, "in") {
                    out(self, "out", s);
                } else {
                    // convert_<from>_<to>: the output's type is the last word
                    let v = Self::value(node, "in").unwrap_or(Val::F(0.0));
                    self.constant_port(node, v, is_float(ty.rsplit('_').next().unwrap_or(&ty)));
                }
            }
            "extract" | "separate2" | "separate3" | "separate4" => {
                self.add(&p, "cycles_separate_xyz");
                self.pass(node, "in", &p, "vector", None);
                if cat == "extract" {
                    let i = Self::value(node, "index").and_then(|v| v.float()).unwrap_or(0.0) as i32;
                    let s = ["x", "y", "z", "a"][i.clamp(0, 3) as usize];
                    out(self, "out", (p.clone(), s.into()));
                } else {
                    for (mx, s) in [
                        ("outr", "x"),
                        ("outg", "y"),
                        ("outb", "z"),
                        ("outa", "a"),
                        ("outx", "x"),
                        ("outy", "y"),
                        ("outz", "z"),
                        ("outw", "a"),
                    ] {
                        out(self, mx, (p.clone(), s.into()));
                    }
                }
            }
            "combine2" | "combine3" | "combine4" => {
                self.add(&p, "cycles_combine_xyz");
                for (mx, s) in [("in1", "x"), ("in2", "y"), ("in3", "z")] {
                    self.pass(node, mx, &p, s, Some(Val::F(0.0)));
                }
                if cat == "combine4" && self.g.input(&p, "in4").is_some() {
                    self.note(format!("{p}: combine4's fourth channel is dropped (Luna's registers carry colour)"));
                }
                out(self, "out", (p.clone(), "vector".into()));
            }
            "hsvadjust" => {
                self.add(&p, "cycles_hue_sat");
                self.pass(node, "in", &p, "color", None);
                let a = Self::value(node, "amount").and_then(|v| v.vec3()).unwrap_or([0.0, 1.0, 1.0]);
                // MaterialX: hue offset in turns, saturation and value multipliers; Cycles' Hue is 0.5 + offset
                self.set(&p, "hue", Val::F(0.5 + a[0]));
                self.set(&p, "saturation", Val::F(a[1]));
                self.set(&p, "value", Val::F(a[2]));
                if self.g.input(&p, "amount").is_some() {
                    self.note(format!("{p}: a wired hsvadjust amount is drawn at its value"));
                }
                out(self, "out", (p.clone(), "color".into()));
            }
            "remap" | "smoothstep" => {
                self.add(&p, "cycles_map_range");
                self.pass(node, "in", &p, "value", Some(Val::F(0.0)));
                if cat == "remap" {
                    self.pass(node, "inlow", &p, "from_min", Some(Val::F(0.0)));
                    self.pass(node, "inhigh", &p, "from_max", Some(Val::F(1.0)));
                    self.pass(node, "outlow", &p, "to_min", Some(Val::F(0.0)));
                    let hi = Self::value(node, "outhigh").and_then(|v| v.float()).unwrap_or(1.0);
                    self.set(&p, "to_max", Val::F(hi));
                    self.set(&p, "clamp", Val::F(0.0));
                } else {
                    self.pass(node, "low", &p, "from_min", Some(Val::F(0.0)));
                    self.pass(node, "high", &p, "from_max", Some(Val::F(1.0)));
                    self.set(&p, "to_min", Val::F(0.0));
                    self.set(&p, "to_max", Val::F(1.0));
                    self.set(&p, "interpolation_type", Val::S("smoothstep".into()));
                }
                if !float {
                    self.note(format!("{p}: {cat} on a {ty} is drawn on its first channel"));
                }
                out(self, "out", (p.clone(), "result".into()));
            }
            "invert" => {
                if float {
                    self.add(&p, "cycles_math");
                    self.set(&p, "math_type", Val::S("subtract".into()));
                    self.pass(node, "amount", &p, "value1", Some(Val::F(1.0)));
                    self.pass(node, "in", &p, "value2", Some(Val::F(0.0)));
                    out(self, "out", (p.clone(), "value".into()));
                } else {
                    self.add(&p, "cycles_vector_math");
                    self.set(&p, "math_type", Val::S("subtract".into()));
                    let a = Self::value(node, "amount").and_then(|v| v.vec3()).unwrap_or([1.0; 3]);
                    self.set(&p, "vector1", Val::V(a.to_vec()));
                    self.pass(node, "in", &p, "vector2", None);
                    out(self, "out", (p.clone(), "vector".into()));
                }
            }
            "noise2d" | "noise3d" | "fractal3d" => {
                self.add(&p, "cycles_noise_texture");
                let coord = if cat == "noise2d" { "texcoord" } else { "position" };
                let have = self.source(node, coord);
                let v = have.unwrap_or_else(|| {
                    let tc = self.helper(&p, "cycles_texture_coordinate");
                    (tc, if cat == "noise2d" { "uv".to_string() } else { "object".to_string() })
                });
                self.wire(&v, &p, "vector");
                self.set(&p, "scale", Val::F(1.0));
                self.set(&p, "normalize", Val::F(1.0));
                if cat == "fractal3d" {
                    let oct = Self::value(node, "octaves").and_then(|v| v.float()).unwrap_or(3.0);
                    self.set(&p, "detail", Val::F((oct - 1.0).max(0.0)));
                    self.set(
                        &p,
                        "lacunarity",
                        Val::F(Self::value(node, "lacunarity").and_then(|v| v.float()).unwrap_or(2.0)),
                    );
                    self.set(
                        &p,
                        "roughness",
                        Val::F(Self::value(node, "diminish").and_then(|v| v.float()).unwrap_or(0.5)),
                    );
                } else {
                    self.set(&p, "detail", Val::F(0.0));
                }
                // MaterialX noise is signed (about -1..1), Cycles' fac 0..1 (0.5 + noise / 2): out = (2 fac - 1) *
                // amplitude + pivot = fac * 2a + (pivot - a)
                let amp = Self::value(node, "amplitude").and_then(|v| v.vec3()).unwrap_or([1.0; 3]);
                let pivot = Self::value(node, "pivot").and_then(|v| v.float()).unwrap_or(0.0);
                if self.g.input(&p, "amplitude").is_some() || self.g.input(&p, "pivot").is_some() {
                    self.note(format!("{p}: a wired noise amplitude / pivot is drawn at its value"));
                }
                if float {
                    let m = self.helper(&p, "cycles_math");
                    self.set(&m, "math_type", Val::S("multiply_add".into()));
                    self.wire(&(p.clone(), "fac".into()), &m, "value1");
                    self.set(&m, "value2", Val::F(2.0 * amp[0]));
                    self.set(&m, "value3", Val::F(pivot - amp[0]));
                    out(self, "out", (m, "value".into()));
                } else {
                    let s = self.helper(&p, "cycles_vector_math");
                    self.set(&s, "math_type", Val::S("multiply".into()));
                    self.wire(&(p.clone(), "color".into()), &s, "vector1");
                    self.set(&s, "vector2", Val::V(amp.iter().map(|a| 2.0 * a).collect()));
                    let a = self.helper(&p, "cycles_vector_math");
                    self.set(&a, "math_type", Val::S("add".into()));
                    self.wire(&(s, "vector".into()), &a, "vector1");
                    self.set(&a, "vector2", Val::V(amp.iter().map(|x| pivot - x).collect()));
                    out(self, "out", (a, "vector".into()));
                }
            }
            "cellnoise2d" | "cellnoise3d" => {
                // one random value per unit cell: white noise of floor(p)
                let coord = if cat == "cellnoise2d" { "texcoord" } else { "position" };
                let v = self.source(node, coord).unwrap_or_else(|| {
                    let tc = self.helper(&p, "cycles_texture_coordinate");
                    (tc, if cat == "cellnoise2d" { "uv".to_string() } else { "object".to_string() })
                });
                let f = self.helper(&p, "cycles_vector_math");
                self.set(&f, "math_type", Val::S("floor".into()));
                self.wire(&v, &f, "vector1");
                self.add(&p, "cycles_white_noise");
                self.wire(&(f, "vector".into()), &p, "vector");
                out(self, "out", (p.clone(), if float { "value" } else { "color" }.into()));
            }
            "worleynoise2d" | "worleynoise3d" => {
                self.add(&p, "cycles_voronoi_texture");
                let coord = if cat == "worleynoise2d" { "texcoord" } else { "position" };
                if let Some(v) = self.source(node, coord) {
                    self.wire(&v, &p, "vector");
                } else {
                    let tc = self.helper(&p, "cycles_texture_coordinate");
                    let s = if cat == "worleynoise2d" { "uv" } else { "object" };
                    self.wire(&(tc, s.into()), &p, "vector");
                }
                self.set(&p, "scale", Val::F(1.0));
                self.pass(node, "jitter", &p, "randomness", Some(Val::F(1.0)));
                out(self, "out", (p.clone(), "distance".into()));
            }
            "ramplr" | "ramptb" | "splitlr" | "splittb" => {
                // the factor: texcoord's u (lr) or v (tb), as it is (ramp) or past `center` (split)
                let tc = self.source(node, "texcoord").unwrap_or_else(|| {
                    let t = self.helper(&p, "cycles_texture_coordinate");
                    (t, "uv".into())
                });
                let sep = self.helper(&p, "cycles_separate_xyz");
                self.wire(&tc, &sep, "vector");
                let axis = if cat.ends_with("lr") { "x" } else { "y" };
                let mut fac: Port = (sep, axis.into());
                if cat.starts_with("split") {
                    let g = self.helper(&p, "cycles_math");
                    self.set(&g, "math_type", Val::S("greater_than".into()));
                    self.wire(&fac, &g, "value1");
                    self.pass(node, "center", &g, "value2", Some(Val::F(0.5)));
                    fac = (g, "value".into());
                }
                let (a, b) = if cat.ends_with("lr") { ("valuel", "valuer") } else { ("valueb", "valuet") };
                self.select(node, fac, b, a, float);
            }
            "place2d" => {
                self.add(&p, "cycles_mapping");
                self.set(&p, "vector_type", Val::S("point".into()));
                if let Some(v) = self.source(node, "texcoord") {
                    self.wire(&v, &p, "vector");
                } else {
                    let tc = self.helper(&p, "cycles_texture_coordinate");
                    self.wire(&(tc, "uv".into()), &p, "vector");
                }
                let s = Self::value(node, "scale").and_then(|v| v.vec3()).unwrap_or([1.0, 1.0, 0.0]);
                let o = Self::value(node, "offset").and_then(|v| v.vec3()).unwrap_or([0.0; 3]);
                let r = Self::value(node, "rotate").and_then(|v| v.float()).unwrap_or(0.0);
                // MaterialX divides by scale (bigger scale = bigger texture) and subtracts offset
                self.set(&p, "scale", Val::V(vec![1.0 / s[0].max(1e-6), 1.0 / s[1].max(1e-6), 1.0]));
                self.set(&p, "location", Val::V(vec![-o[0], -o[1], 0.0]));
                self.set(&p, "rotation", Val::V(vec![0.0, 0.0, -r.to_radians()]));
                if Self::value(node, "pivot").is_some() {
                    self.note(format!("{p}: place2d's pivot is drawn at the origin"));
                }
                out(self, "out", (p.clone(), "vector".into()));
            }
            "checkerboard" => {
                self.add(&p, "cycles_checker_texture");
                self.pass(node, "color1", &p, "color1", Some(Val::V(vec![1.0, 1.0, 1.0])));
                self.pass(node, "color2", &p, "color2", Some(Val::V(vec![0.0, 0.0, 0.0])));
                let t = Self::value(node, "uvtiling").and_then(|v| v.vec3()).unwrap_or([8.0, 8.0, 0.0]);
                self.set(&p, "scale", Val::F(t[0]));
                if let Some(v) = self.source(node, "texcoord") {
                    self.wire(&v, &p, "vector");
                } else {
                    let tc = self.helper(&p, "cycles_texture_coordinate");
                    self.wire(&(tc, "uv".into()), &p, "vector");
                }
                out(self, "out", (p.clone(), "color".into()));
            }
            _ => self.note(format!("{p}: {} has no Luna twin; what it feeds keeps its default", node.id)),
        }
    }

    fn constant_port(&mut self, node: &Node, v: Val, float: bool) {
        let p = node.path.clone();
        if float {
            self.add(&p, "cycles_value");
            self.set(&p, "value", Val::F(v.float().unwrap_or(0.0)));
            self.ports.insert((p.clone(), "out".into()), (p, "value".into()));
        } else {
            self.add(&p, "cycles_rgb");
            self.set(&p, "color", Val::V(v.vec3().unwrap_or([0.0; 3]).to_vec()));
            self.ports.insert((p.clone(), "out".into()), (p, "color".into()));
        }
    }

    /// add / subtract / multiply / divide / modulo / min / max / power: Math on floats, Vector Math on vectors (a
    /// float second argument, the "FA" nodedefs, promoted to a vector); power on vectors per channel.
    fn binary(&mut self, node: &Node, cat: &str, ty: &str, float: bool) {
        let p = node.path.clone();
        let op = match cat {
            "add" => "add",
            "subtract" => "subtract",
            "multiply" => "multiply",
            "divide" => "divide",
            "modulo" => "modulo",
            "min" => "minimum",
            "max" => "maximum",
            _ => "power",
        };
        let default2 = if matches!(cat, "multiply" | "divide" | "power") { 1.0 } else { 0.0 };
        if float {
            self.add(&p, "cycles_math");
            self.set(&p, "math_type", Val::S(op.into()));
            self.pass(node, "in1", &p, "value1", Some(Val::F(0.0)));
            self.pass(node, "in2", &p, "value2", Some(Val::F(default2)));
            self.ports.insert((p.clone(), "out".into()), (p, "value".into()));
            return;
        }
        let fa = ty.ends_with("FA");
        if cat == "power" {
            // per channel: separate both, three Math power nodes, combine
            let a = self.helper(&p, "cycles_separate_xyz");
            if let Some(s) = self.source(node, "in1") {
                self.wire(&s, &a, "vector");
            } else {
                let v = Self::value(node, "in1").and_then(|v| v.vec3()).unwrap_or([0.0; 3]);
                self.set(&a, "vector", Val::V(v.to_vec()));
            }
            let e2 = self.source(node, "in2");
            let b = if fa {
                None
            } else {
                let b = self.helper(&p, "cycles_separate_xyz");
                if let Some(s) = e2.clone() {
                    self.wire(&s, &b, "vector");
                } else {
                    let v = Self::value(node, "in2").and_then(|v| v.vec3()).unwrap_or([1.0; 3]);
                    self.set(&b, "vector", Val::V(v.to_vec()));
                }
                Some(b)
            };
            self.add(&p, "cycles_combine_xyz");
            for k in ["x", "y", "z"] {
                let m = self.helper(&p, "cycles_math");
                self.set(&m, "math_type", Val::S("power".into()));
                self.wire(&(a.clone(), k.into()), &m, "value1");
                match (&b, &e2) {
                    (Some(b), _) => self.wire(&(b.clone(), k.into()), &m, "value2"),
                    (None, Some(e)) => self.wire(e, &m, "value2"),
                    (None, None) => {
                        let v = Self::value(node, "in2").and_then(|v| v.float()).unwrap_or(1.0);
                        self.set(&m, "value2", Val::F(v));
                    }
                }
                self.wire(&(m, "value".into()), &p, k);
            }
            self.ports.insert((p.clone(), "out".into()), (p, "vector".into()));
            return;
        }
        self.add(&p, "cycles_vector_math");
        if fa && matches!(cat, "multiply" | "divide") {
            // vector times a float: Scale (divide: scale by 1 / x when x is a value; a wired divisor is promoted)
            if cat == "multiply" || self.g.input(&p, "in2").is_none() {
                self.set(&p, "math_type", Val::S("scale".into()));
                self.pass(node, "in1", &p, "vector1", None);
                if let Some(s) = self.source(node, "in2") {
                    self.wire(&s, &p, "scale");
                } else {
                    let v = Self::value(node, "in2").and_then(|v| v.float()).unwrap_or(1.0);
                    self.set(
                        &p,
                        "scale",
                        Val::F(if cat == "divide" { 1.0 / if v == 0.0 { 1.0 } else { v } } else { v }),
                    );
                }
                self.ports.insert((p.clone(), "out".into()), (p, "vector".into()));
                return;
            }
        }
        self.set(&p, "math_type", Val::S(op.into()));
        self.pass(node, "in1", &p, "vector1", None);
        if let Some(s) = self.vec_source(node, "in2", fa) {
            self.wire(&s, &p, "vector2");
        } else {
            let v = Self::value(node, "in2").and_then(|v| v.vec3()).unwrap_or([default2; 3]);
            self.set(&p, "vector2", Val::V(v.to_vec()));
        }
        self.ports.insert((p.clone(), "out".into()), (p, "vector".into()));
    }

    fn unary(&mut self, node: &Node, cat: &str, float: bool) {
        let p = node.path.clone();
        let op = match cat {
            "absval" => "absolute",
            "floor" => "floor",
            "ceil" => "ceil",
            "round" => "round",
            "sin" => "sine",
            "cos" => "cosine",
            "tan" => "tangent",
            "sqrt" => "sqrt",
            "sign" => "sign",
            "exp" => "exponent",
            _ => "logarithm",
        };
        let vector_has = matches!(cat, "absval" | "floor" | "ceil" | "sin" | "cos" | "tan");
        if !float && vector_has {
            self.add(&p, "cycles_vector_math");
            self.set(&p, "math_type", Val::S(op.into()));
            self.pass(node, "in", &p, "vector1", None);
            self.ports.insert((p.clone(), "out".into()), (p, "vector".into()));
            return;
        }
        if !float {
            // per channel through Math
            let s = self.helper(&p, "cycles_separate_xyz");
            self.pass(node, "in", &s, "vector", None);
            self.add(&p, "cycles_combine_xyz");
            for k in ["x", "y", "z"] {
                let m = self.helper(&p, "cycles_math");
                self.set(&m, "math_type", Val::S(op.into()));
                self.wire(&(s.clone(), k.into()), &m, "value1");
                if cat == "ln" {
                    self.set(&m, "value2", Val::F(std::f32::consts::E));
                }
                self.wire(&(m, "value".into()), &p, k);
            }
            self.ports.insert((p.clone(), "out".into()), (p, "vector".into()));
            return;
        }
        self.add(&p, "cycles_math");
        self.set(&p, "math_type", Val::S(op.into()));
        self.pass(node, "in", &p, "value1", Some(Val::F(0.0)));
        if cat == "ln" {
            self.set(&p, "value2", Val::F(std::f32::consts::E));
        }
        self.ports.insert((p.clone(), "out".into()), (p, "value".into()));
    }

    /// mix(fg, bg, mix): Cycles' Mix (a = bg, b = fg) for colours and vectors; on floats bg + (fg - bg) * mix.
    fn mix(&mut self, node: &Node, float: bool) {
        let p = node.path.clone();
        if float {
            let d = self.helper(&p, "cycles_math");
            self.set(&d, "math_type", Val::S("subtract".into()));
            self.pass(node, "fg", &d, "value1", Some(Val::F(0.0)));
            self.pass(node, "bg", &d, "value2", Some(Val::F(0.0)));
            self.add(&p, "cycles_math");
            self.set(&p, "math_type", Val::S("multiply_add".into()));
            self.wire(&(d, "value".into()), &p, "value1");
            self.pass(node, "mix", &p, "value2", Some(Val::F(0.0)));
            self.pass(node, "bg", &p, "value3", Some(Val::F(0.0)));
            self.ports.insert((p.clone(), "out".into()), (p, "value".into()));
            return;
        }
        self.add(&p, "cycles_mix");
        self.set(&p, "data_type", Val::S("rgba".into()));
        self.set(&p, "blend_type", Val::S("mix".into()));
        self.pass(node, "bg", &p, "a", Some(Val::V(vec![0.0; 3])));
        self.pass(node, "fg", &p, "b", Some(Val::V(vec![0.0; 3])));
        if let Some(s) = self.source(node, "mix") {
            self.wire(&s, &p, "factor");
        } else {
            let v = Self::value(node, "mix").and_then(|v| v.float()).unwrap_or(0.0);
            self.set(&p, "factor", Val::F(v));
        }
        self.ports.insert((p.clone(), "out".into()), (p, "result".into()));
    }

    /// The node's output: `when_true` where `fac` is 1, `when_false` where 0 (a 0 / 1 factor; ramps take it smoothly).
    fn select(&mut self, node: &Node, fac: Port, when_true: &str, when_false: &str, float: bool) {
        let p = node.path.clone();
        if float {
            let d = self.helper(&p, "cycles_math");
            self.set(&d, "math_type", Val::S("subtract".into()));
            self.pass(node, when_true, &d, "value1", Some(Val::F(0.0)));
            self.pass(node, when_false, &d, "value2", Some(Val::F(0.0)));
            self.add(&p, "cycles_math");
            self.set(&p, "math_type", Val::S("multiply_add".into()));
            self.wire(&(d, "value".into()), &p, "value1");
            self.wire(&fac, &p, "value2");
            self.pass(node, when_false, &p, "value3", Some(Val::F(0.0)));
            self.ports.insert((p.clone(), "out".into()), (p, "value".into()));
        } else {
            self.add(&p, "cycles_mix");
            self.set(&p, "data_type", Val::S("rgba".into()));
            self.set(&p, "blend_type", Val::S("mix".into()));
            self.pass(node, when_false, &p, "a", Some(Val::V(vec![0.0; 3])));
            self.pass(node, when_true, &p, "b", Some(Val::V(vec![0.0; 3])));
            self.wire(&fac, &p, "factor");
            self.ports.insert((p.clone(), "out".into()), (p, "result".into()));
        }
    }

    /// The surface: Principled BSDF with OpenPBR 1.1's (or Standard Surface's) inputs on Principled's.
    fn surface(&mut self, node: &Node, standard: bool) {
        let p = node.path.clone();
        self.add(&p, "cycles_principled_bsdf");
        self.out.terminal = p.clone();
        // (MaterialX input, Principled input, factor applied to a value / a wire)
        let (map, weight, unused) = if standard {
            (STANDARD_MAP, "base", STANDARD_UNDRAWN)
        } else {
            (OPENPBR_MAP, "base_weight", OPENPBR_UNDRAWN)
        };
        for &(mx, cy, k) in map {
            match self.source(node, mx) {
                Some(w) if k != 1.0 => {
                    let m = self.helper(&p, "cycles_math");
                    self.set(&m, "math_type", Val::S("multiply".into()));
                    self.wire(&w, &m, "value1");
                    self.set(&m, "value2", Val::F(k));
                    self.wire(&(m, "value".into()), &p, cy);
                }
                Some(w) => self.wire(&w, &p, cy),
                None => {
                    if let Some(v) = Self::value(node, mx) {
                        let v = match (v, k != 1.0) {
                            (Val::F(x), true) => Val::F(x * k),
                            (v, _) => v,
                        };
                        self.set(&p, cy, v);
                    }
                }
            }
        }
        // base colour times its weight (Principled has no base weight)
        let wv = Self::value(node, weight).and_then(|v| v.float());
        let ww = self.source(node, weight);
        let bc = self.source(node, "base_color");
        if ww.is_some() || wv.map_or(false, |w| (w - 1.0).abs() > 1e-6) {
            let s = self.helper(&p, "cycles_vector_math");
            self.set(&s, "math_type", Val::S("scale".into()));
            match bc {
                Some(c) => self.wire(&c, &s, "vector1"),
                None => {
                    let c = Self::value(node, "base_color").and_then(|v| v.vec3()).unwrap_or([0.8; 3]);
                    self.set(&s, "vector1", Val::V(c.to_vec()));
                }
            }
            match ww {
                Some(w) => self.wire(&w, &s, "scale"),
                None => self.set(&s, "scale", Val::F(wv.unwrap_or(1.0))),
            }
            self.wire(&(s, "vector".into()), &p, "base_color");
            // the constant the reader takes when the program is dropped: the product too
            if self.g.input(&node.path, "base_color").is_none() && self.g.input(&node.path, weight).is_none() {
                let c = Self::value(node, "base_color").and_then(|v| v.vec3()).unwrap_or([0.8; 3]);
                let w = wv.unwrap_or(1.0);
                self.set(&p, "base_color", Val::V(c.iter().map(|x| x * w).collect()));
            }
        } else if let Some(c) = bc {
            self.wire(&c, &p, "base_color");
        } else if let Some(v) = Self::value(node, "base_color") {
            self.set(&p, "base_color", v);
        }
        // thin film: OpenPBR's thickness is in micrometres by default (or an authored unit) and has a weight;
        // Principled's in nanometres
        if !standard {
            let w = Self::value(node, "thin_film_weight").and_then(|v| v.float()).unwrap_or(0.0);
            if w > 1e-4 || self.g.input(&p, "thin_film_weight").is_some() {
                let tf_scale = if let Some(u) = self.g.input_unit(&p, "thin_film_thickness").map(str::to_string) {
                    if let Some(m) = unit_in_metres(&u) {
                        (m * 1e9) as f32
                    } else {
                        self.note(format!("{p}: unknown unit {u:?} on thin_film_thickness; using micrometre"));
                        1000.0
                    }
                } else {
                    1000.0
                };
                match self.source(node, "thin_film_thickness") {
                    Some(t) => {
                        let m = self.helper(&p, "cycles_math");
                        self.set(&m, "math_type", Val::S("multiply".into()));
                        self.wire(&t, &m, "value1");
                        self.set(&m, "value2", Val::F(tf_scale));
                        self.wire(&(m, "value".into()), &p, "thin_film_thickness");
                    }
                    None => {
                        let t = Self::value(node, "thin_film_thickness").and_then(|v| v.float()).unwrap_or(0.5);
                        self.set(&p, "thin_film_thickness", Val::F(t * tf_scale));
                    }
                }
                if w < 0.999 {
                    self.note(format!("{p}: thin_film_weight {w} is drawn as a full film"));
                }
            }
        }
        // both surfaces' glass colour is transmission_color, white by default; Cycles' Principled tints glass by the
        // base colour instead, so the default is written out (the Sync reads an authored transmission_color as the
        // glass colour)
        if self.g.input(&p, "transmission_color").is_none() && Self::value(node, "transmission_color").is_none() {
            self.set(&p, "transmission_color", Val::V(vec![1.0, 1.0, 1.0]));
        }
        // standard surface's opacity is a colour: its average is the alpha
        if standard {
            if let Some(o) = self.source(node, "opacity") {
                let b = self.helper(&p, "cycles_rgb_to_bw");
                self.wire(&o, &b, "color");
                self.wire(&(b, "val".into()), &p, "alpha");
            } else if let Some(o) = Self::value(node, "opacity").and_then(|v| v.vec3()) {
                self.set(&p, "alpha", Val::F((o[0] + o[1] + o[2]) / 3.0));
            }
        }
        // the spec's defaults where Principled's differ, then OpenPBR's specular anisotropy on Principled's
        let defaults = if standard { STANDARD_DEFAULTS } else { OPENPBR_DEFAULTS };
        for &(mx, cy, v) in defaults {
            let authored = Self::value(node, mx).is_some() || self.g.input(&p, mx).is_some();
            let set = self.out.rels.iter().any(|r| r.dst == p && r.input == cy)
                || self.out.node(&p).map_or(false, |n| n.params.contains_key(cy));
            if !authored && !set {
                self.set(&p, cy, if v.len() == 1 { Val::F(v[0]) } else { Val::V(v.to_vec()) });
            }
        }
        if !standard {
            self.openpbr_specular_anisotropy(node, &p);
            // OpenPBR's lengths are centimetres unless the input authors a unit; an unset subsurface_radius is the
            // spec's 1 cm
            let cm_k = self.g.cm_to_scene.unwrap_or(0.01);
            let radius_set =
                Self::value(node, "subsurface_radius").is_some() || self.g.input(&p, "subsurface_radius").is_some();
            if !radius_set {
                self.set(&p, "subsurface_scale", Val::F(cm_k));
            } else if let Some(k) = self.length_factor(&p, "subsurface_radius", Some(0.01)) {
                self.scale_length(&p, "subsurface_scale", k);
            }
            if let Some(k) = self.length_factor(&p, "transmission_depth", Some(0.01)) {
                self.scale_length(&p, "absorption_distance", k);
            }
        } else {
            // Standard Surface's lengths are scene units unless an input explicitly authors a unit
            if let Some(k) = self.length_factor(&p, "transmission_depth", None) {
                self.scale_length(&p, "absorption_distance", k);
            }
            if let Some(k) = self.length_factor(&p, "subsurface_scale", None) {
                self.scale_length(&p, "subsurface_scale", k);
            }
            if let Some(u) = self.g.input_unit(&p, "thin_film_thickness").and_then(unit_in_metres) {
                self.scale_length(&p, "thin_film_thickness", (u * 1e9) as f32);
            }
        }
        for k in unused {
            if Self::value(node, k).is_some() || self.g.input(&p, k).is_some() {
                self.note(format!("{p}: {k} is not drawn by Luna yet"));
            }
        }
    }
    /// OpenPBR's specular_roughness_anisotropy on Principled's: OpenPBR 1.1 makes alpha_t = r^2 sqrt(2 / (1 + (1 -
    /// a)^2)), alpha_b = (1 - a) alpha_t; Luna's Principled (bsdf.slang anisoAlphas) alpha / aspect and alpha * aspect,
    /// aspect^2 = 1 - 0.9 c. The same ratio: c = a / 0.9; the same area (alpha_t alpha_b = alpha'^2): the Principled
    /// roughness r' = r k, k = (2 (1 - a) / (1 + (1 - a)^2))^(1/4). Constants fold here; a wired anisotropy becomes
    /// Math nodes (the roughness's wire, if any, goes through them).
    /// Scale factor from a MaterialX length input's authored unit (`D`, or `default_metres` when absent) to scene
    /// units: `unit_in_metres / metersPerUnit`. None when neither an authored unit nor a spec default applies.
    fn length_factor(&mut self, p: &str, mx_input: &str, default_metres: Option<f64>) -> Option<f32> {
        let cm_to_scene = self.g.cm_to_scene.unwrap_or(0.01) as f64;
        let meters_per_unit = 0.01 / cm_to_scene;
        if let Some(u) = self.g.input_unit(p, mx_input).map(str::to_string) {
            if let Some(m) = unit_in_metres(&u) {
                return Some((m / meters_per_unit) as f32);
            }
            self.note(format!("{p}: unknown unit {u:?} on {mx_input}; using default unit"));
        }
        default_metres.map(|m| (m / meters_per_unit) as f32)
    }

    /// Lowered input `cy` of `p` times `k` (a length's unit change): its value scaled, or its wire through a Math
    /// multiply.
    fn scale_length(&mut self, p: &str, cy: &str, k: f32) {
        if let Some(i) = self.out.rels.iter().position(|r| r.dst == p && r.input == cy) {
            let r = self.out.rels.remove(i);
            let m = self.helper(p, "cycles_math");
            self.set(&m, "math_type", Val::S("multiply".into()));
            self.wire(&(r.src, r.out), &m, "value1");
            self.set(&m, "value2", Val::F(k));
            self.wire(&(m, "value".into()), p, cy);
        } else if let Some(x) = self.out.node(p).and_then(|n| n.params.get(cy)).and_then(|v| v.float()) {
            self.set(p, cy, Val::F(x * k));
        }
    }

    fn openpbr_specular_anisotropy(&mut self, node: &Node, p: &str) {
        const NAME: &str = "specular_roughness_anisotropy";
        let a_wire = self.source(node, NAME);
        let a_val = Self::value(node, NAME).and_then(|v| v.float()).unwrap_or(0.0).clamp(0.0, 1.0);
        if a_wire.is_none() && a_val <= 1e-6 {
            return;
        }
        let r_wire: Option<Port> = self
            .out
            .rels
            .iter()
            .position(|r| r.dst == p && r.input == "roughness")
            .map(|i| self.out.rels.remove(i))
            .map(|r| (r.src, r.out));
        let r_val = self.out.node(p).and_then(|n| n.params.get("roughness")).and_then(|v| v.float()).unwrap_or(0.3);
        let math = |s: &mut Self, op: &str| {
            let m = s.helper(p, "cycles_math");
            s.set(&m, "math_type", Val::S(op.into()));
            m
        };
        let k_port: Port = match a_wire {
            None => {
                let s1 = 1.0 - a_val;
                self.set(p, "anisotropic", Val::F((a_val / 0.9).min(1.0)));
                let k = (2.0 * s1 / (1.0 + s1 * s1)).max(0.0).powf(0.25);
                if r_wire.is_none() {
                    self.set(p, "roughness", Val::F(r_val * k));
                    return;
                }
                let c = self.helper(p, "cycles_value");
                self.set(&c, "value", Val::F(k));
                (c, "value".into())
            }
            Some(a) => {
                let c = math(self, "multiply");
                self.wire(&a, &c, "value1");
                self.set(&c, "value2", Val::F(1.0 / 0.9));
                self.set(&c, "use_clamp", Val::F(1.0));
                self.wire(&(c, "value".into()), p, "anisotropic");
                let s1 = math(self, "subtract");
                self.set(&s1, "value1", Val::F(1.0));
                self.wire(&a, &s1, "value2");
                let num = math(self, "multiply");
                self.wire(&(s1.clone(), "value".into()), &num, "value1");
                self.set(&num, "value2", Val::F(2.0));
                let den = math(self, "multiply_add");
                self.wire(&(s1.clone(), "value".into()), &den, "value1");
                self.wire(&(s1, "value".into()), &den, "value2");
                self.set(&den, "value3", Val::F(1.0));
                let q = math(self, "divide");
                self.wire(&(num, "value".into()), &q, "value1");
                self.wire(&(den, "value".into()), &q, "value2");
                let k = math(self, "power");
                self.wire(&(q, "value".into()), &k, "value1");
                self.set(&k, "value2", Val::F(0.25));
                (k, "value".into())
            }
        };
        let rr = math(self, "multiply");
        self.wire(&k_port, &rr, "value1");
        match r_wire {
            Some(r) => self.wire(&r, &rr, "value2"),
            None => self.set(&rr, "value2", Val::F(r_val)),
        }
        self.wire(&(rr, "value".into()), p, "roughness");
    }
}

/// Standard Surface input → Principled input, factor on the value (or wire).
const STANDARD_MAP: &[(&str, &str, f32)] = &[
    ("diffuse_roughness", "diffuse_roughness", 1.0),
    ("metalness", "metallic", 1.0),
    ("specular", "specular_ior_level", 0.5),
    ("specular_color", "specular_tint", 1.0),
    ("specular_roughness", "roughness", 1.0),
    ("specular_IOR", "ior", 1.0),
    ("specular_anisotropy", "anisotropic", 1.0),
    ("specular_rotation", "anisotropic_rotation", 1.0),
    ("transmission", "transmission_weight", 1.0),
    ("transmission_color", "transmission_color", 1.0),
    ("transmission_depth", "absorption_distance", 1.0),
    ("transmission_scatter", "transmission_scatter", 1.0),
    ("transmission_scatter_anisotropy", "transmission_scatter_anisotropy", 1.0),
    ("subsurface", "subsurface_weight", 1.0),
    ("subsurface_color", "subsurface_color", 1.0),
    ("subsurface_radius", "subsurface_radius", 1.0),
    ("subsurface_scale", "subsurface_scale", 1.0),
    ("subsurface_anisotropy", "subsurface_anisotropy", 1.0),
    ("sheen", "sheen_weight", 1.0),
    ("sheen_color", "sheen_tint", 1.0),
    ("sheen_roughness", "sheen_roughness", 1.0),
    ("coat", "coat_weight", 1.0),
    ("coat_color", "coat_tint", 1.0),
    ("coat_roughness", "coat_roughness", 1.0),
    ("coat_IOR", "coat_ior", 1.0),
    ("coat_anisotropy", "coat_roughness_anisotropy", 1.0),
    ("coat_normal", "coat_normal", 1.0),
    ("thin_film_thickness", "thin_film_thickness", 1.0),
    ("thin_film_IOR", "thin_film_ior", 1.0),
    ("emission_color", "emission_color", 1.0),
    ("emission", "emission_strength", 1.0),
    ("thin_walled", "thin_wall", 1.0),
    ("normal", "normal", 1.0),
    ("tangent", "tangent", 1.0),
];
/// Standard Surface inputs Luna does not draw yet (said in the notes when authored).
const STANDARD_UNDRAWN: &[&str] = &[
    "transmission_dispersion",
    "coat_rotation",
    "coat_affect_color",
    "coat_affect_roughness",
    "transmission_extra_roughness",
];
/// OpenPBR 1.1 input → Principled input, factor on the value (or wire).
const OPENPBR_MAP: &[(&str, &str, f32)] = &[
    ("base_metalness", "metallic", 1.0),
    ("base_diffuse_roughness", "diffuse_roughness", 1.0),
    ("specular_weight", "specular_ior_level", 0.5),
    ("specular_color", "specular_tint", 1.0),
    ("specular_roughness", "roughness", 1.0),
    ("specular_ior", "ior", 1.0),
    ("transmission_weight", "transmission_weight", 1.0),
    ("transmission_color", "transmission_color", 1.0),
    ("transmission_depth", "absorption_distance", 1.0),
    ("transmission_dispersion_scale", "transmission_dispersion_scale", 1.0),
    ("transmission_dispersion_abbe_number", "transmission_dispersion_abbe_number", 1.0),
    ("transmission_scatter", "transmission_scatter", 1.0),
    ("transmission_scatter_anisotropy", "transmission_scatter_anisotropy", 1.0),
    ("subsurface_weight", "subsurface_weight", 1.0),
    ("subsurface_color", "subsurface_color", 1.0),
    ("subsurface_radius", "subsurface_scale", 1.0),
    ("subsurface_radius_scale", "subsurface_radius", 1.0),
    ("subsurface_scatter_anisotropy", "subsurface_anisotropy", 1.0),
    ("coat_weight", "coat_weight", 1.0),
    ("coat_color", "coat_tint", 1.0),
    ("coat_roughness", "coat_roughness", 1.0),
    ("coat_ior", "coat_ior", 1.0),
    ("coat_darkening", "coat_darkening", 1.0),
    ("coat_roughness_anisotropy", "coat_roughness_anisotropy", 1.0),
    ("fuzz_weight", "sheen_weight", 1.0),
    ("fuzz_color", "sheen_tint", 1.0),
    ("fuzz_roughness", "sheen_roughness", 1.0),
    ("emission_color", "emission_color", 1.0),
    ("emission_luminance", "emission_strength", 1.0),
    ("thin_film_ior", "thin_film_ior", 1.0),
    ("geometry_opacity", "alpha", 1.0),
    ("geometry_thin_walled", "thin_wall", 1.0),
    ("geometry_normal", "normal", 1.0),
    ("geometry_coat_normal", "coat_normal", 1.0),
    ("geometry_coat_tangent", "coat_tangent", 1.0),
    ("geometry_tangent", "tangent", 1.0),
];
/// OpenPBR inputs Luna does not draw yet (said in the notes when authored): none left.
const OPENPBR_UNDRAWN: &[&str] = &[];
/// OpenPBR 1.1's defaults where Principled's differ, written when the input is neither set nor wired (unitless
/// inputs only: the length inputs follow the scene's units, not the spec's default centimetres).
const OPENPBR_DEFAULTS: &[(&str, &str, &[f32])] = &[
    ("specular_roughness", "roughness", &[0.3]),
    ("coat_roughness", "coat_roughness", &[0.0]),
    ("coat_ior", "coat_ior", &[1.6]),
    ("thin_film_ior", "thin_film_ior", &[1.4]),
    ("subsurface_radius_scale", "subsurface_radius", &[1.0, 0.5, 0.25]),
];
/// Standard Surface's defaults where Principled's differ (as OPENPBR_DEFAULTS).
const STANDARD_DEFAULTS: &[(&str, &str, &[f32])] = &[
    ("specular_roughness", "roughness", &[0.2]),
    ("coat_roughness", "coat_roughness", &[0.1]),
    ("subsurface_radius", "subsurface_radius", &[1.0, 1.0, 1.0]),
];

/// The graph lowered to the Cycles nodes Luna's SVM compiler takes (its surface: `cycles_principled_bsdf`, the
/// terminal). A graph with no MaterialX surface comes back as it was.
pub fn lower(g: &Graph) -> Graph {
    if !is_materialx(g) {
        return g.clone();
    }
    let mut l = Lower { g, out: Graph::default(), ports: HashMap::new(), seen: HashMap::new(), helpers: 0 };
    // the terminal's surface first (a surfacematerial points at it), else the first MaterialX surface
    let start = g.node(&g.terminal).cloned().filter(|n| category(&n.id).is_some()).or_else(|| {
        g.nodes.iter().find(|n| matches!(category(&n.id), Some(("open_pbr_surface" | "standard_surface", _)))).cloned()
    });
    if let Some(n) = start {
        l.lower_node(&n);
    }
    l.out
}

/// The SVM opcode svm.slang runs for each Cycles node kind the lowering makes (svm.slang's SVM_* constants; the
/// Principled node writes the BSDF's slots with SET_BSDF). Tests hold the lowering to these.
pub const SVM_OPS: &[(&str, &str)] = &[
    ("cycles_image_texture", "SVM_IMAGE_TEX"),
    ("cycles_texture_coordinate", "SVM_TEX_COORD"),
    ("cycles_mapping", "SVM_MAPPING"),
    ("cycles_math", "SVM_MATH"),
    ("cycles_vector_math", "SVM_VECTOR_MATH"),
    ("cycles_mix", "SVM_MIX_COLOR"),
    ("cycles_map_range", "SVM_MAP_RANGE"),
    ("cycles_clamp", "SVM_MAP_RANGE"),
    ("cycles_hue_sat", "SVM_HSV"),
    ("cycles_rgb_to_bw", "SVM_COLOR_UNARY"),
    ("cycles_separate_xyz", "SVM_SEP_COMB"),
    ("cycles_separate_color", "SVM_SEP_COMB"),
    ("cycles_combine_xyz", "SVM_SEP_COMB"),
    ("cycles_value", "SVM_CONST4"),
    ("cycles_rgb", "SVM_CONST4"),
    ("cycles_attribute", "SVM_ATTRIBUTE"),
    ("cycles_noise_texture", "SVM_NOISE_TEX"),
    ("cycles_white_noise", "SVM_WHITE_NOISE"),
    ("cycles_voronoi_texture", "SVM_VORONOI_TEX"),
    ("cycles_checker_texture", "SVM_CHECKER_TEX"),
    ("cycles_normal_map", "SVM_NORMAL_MAP"),
    ("cycles_bump", "SVM_BUMP_HEIGHT"),
    ("cycles_principled_bsdf", "SVM_SET_BSDF"),
];

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(g: &Graph) -> Vec<String> {
        let mut v: Vec<String> = g.nodes.iter().map(|n| n.id.clone()).collect();
        v.sort();
        v
    }
    fn wired(g: &Graph, dst: &str, input: &str) -> Option<(String, String)> {
        g.rels.iter().find(|r| r.dst == dst && r.input == input).map(|r| {
            let id = g.node(&r.src).map(|n| n.id.clone()).unwrap_or_default();
            (id, r.out.clone())
        })
    }

    /// An OpenPBR surface fed by a texture coordinate, an image (its colour) and a float image (roughness) through
    /// a multiply: Principled, its base colour wired from the image, its roughness from Math multiply over a
    /// separate's red; the constants mapped (metalness, specular weight halved onto specular_ior_level, fuzz →
    /// sheen, thin film µm → nm).
    #[test]
    fn an_openpbr_graph_becomes_principled_and_its_patterns() {
        let src = "\
N /m/surf ND_open_pbr_surface_surfaceshader
N /m/tc ND_texcoord_vector2
N /m/img ND_image_color3
N /m/rimg ND_image_float
N /m/mul ND_multiply_float
P /m/surf base_metalness f 1
P /m/surf specular_weight f 0.8
P /m/surf fuzz_weight f 0.25
P /m/surf thin_film_weight f 1
P /m/surf thin_film_thickness f 0.4
P /m/img file a textures/albedo.png
P /m/rimg file a textures/rough.png
P /m/mul in2 f 0.5
R /m/tc out /m/img texcoord
R /m/tc out /m/rimg texcoord
R /m/img out /m/surf base_color
R /m/rimg out /m/mul in1
R /m/mul out /m/surf specular_roughness
T /m/surf
";
        let g = lower(&Graph::parse(src));
        assert_eq!(g.terminal, "/m/surf");
        let surf = g.node("/m/surf").unwrap();
        assert_eq!(surf.id, "cycles_principled_bsdf");
        assert_eq!(surf.params.get("metallic"), Some(&Val::F(1.0)));
        assert_eq!(surf.params.get("specular_ior_level"), Some(&Val::F(0.4)));
        assert_eq!(surf.params.get("sheen_weight"), Some(&Val::F(0.25)));
        assert_eq!(surf.params.get("thin_film_thickness"), Some(&Val::F(400.0)));
        assert_eq!(wired(&g, "/m/surf", "base_color"), Some(("cycles_image_texture".into(), "color".into())));
        assert_eq!(wired(&g, "/m/surf", "roughness"), Some(("cycles_math".into(), "value".into())));
        assert_eq!(wired(&g, "/m/mul", "value1"), Some(("cycles_separate_color".into(), "r".into())));
        assert_eq!(wired(&g, "/m/img", "vector"), Some(("cycles_texture_coordinate".into(), "uv".into())));
        assert_eq!(g.node("/m/img").unwrap().params.get("filename"), Some(&Val::A("textures/albedo.png".into())));
        assert_eq!(g.node("/m/mul").unwrap().params.get("math_type"), Some(&Val::S("multiply".into())));
        assert_eq!(
            kinds(&g),
            [
                "cycles_image_texture",
                "cycles_image_texture",
                "cycles_math",
                "cycles_principled_bsdf",
                "cycles_separate_color",
                "cycles_texture_coordinate"
            ]
        );
        assert!(g.notes.is_empty(), "{:?}", g.notes);
    }

    /// A normal map and a colour mix over noise: normal_map wired into Principled's normal, Mix (a = bg, b = fg)
    /// into base colour, the noise rescaled to MaterialX's signed range (fac * 2a + pivot - a), a vector multiplied
    /// by a float ("FA") as Vector Math Scale; base_weight folded into the base colour.
    #[test]
    fn mixes_noise_normal_maps_and_vector_float_ops_lower_node_for_node() {
        let src = "\
N /m/surf ND_open_pbr_surface_surfaceshader
N /m/nimg ND_image_vector3
N /m/nmap ND_normalmap
N /m/noise ND_noise2d_float
N /m/mix ND_mix_color3
N /m/scale ND_multiply_vector3FA
P /m/surf base_weight f 0.5
P /m/nimg file a n.png
P /m/noise amplitude f 0.5
P /m/noise pivot f 0.5
P /m/mix fg v 1 0 0
P /m/mix bg v 0 0 1
P /m/scale in2 f 2
R /m/nimg out /m/nmap in
R /m/nmap out /m/scale in1
R /m/scale out /m/surf geometry_normal
R /m/noise out /m/mix mix
R /m/mix out /m/surf base_color
T /m/surf
";
        let g = lower(&Graph::parse(src));
        assert_eq!(wired(&g, "/m/surf", "normal"), Some(("cycles_vector_math".into(), "vector".into())));
        assert_eq!(wired(&g, "/m/scale", "vector1"), Some(("cycles_normal_map".into(), "normal".into())));
        assert_eq!(g.node("/m/scale").unwrap().params.get("math_type"), Some(&Val::S("scale".into())));
        assert_eq!(g.node("/m/scale").unwrap().params.get("scale"), Some(&Val::F(2.0)));
        assert_eq!(wired(&g, "/m/nmap", "color"), Some(("cycles_image_texture".into(), "color".into())));
        let mix = g.node("/m/mix").unwrap();
        assert_eq!(mix.id, "cycles_mix");
        assert_eq!(mix.params.get("a"), Some(&Val::V(vec![0.0, 0.0, 1.0])));
        assert_eq!(mix.params.get("b"), Some(&Val::V(vec![1.0, 0.0, 0.0])));
        // the noise: fac * 2a + (pivot - a) = fac * 1 + 0
        let (fid, _) = wired(&g, "/m/mix", "factor").unwrap();
        assert_eq!(fid, "cycles_math");
        let fma = g.rels.iter().find(|r| r.dst == "/m/mix" && r.input == "factor").unwrap().src.clone();
        let fma = g.node(&fma).unwrap();
        assert_eq!(fma.params.get("math_type"), Some(&Val::S("multiply_add".into())));
        assert_eq!(fma.params.get("value2"), Some(&Val::F(1.0)));
        assert_eq!(fma.params.get("value3"), Some(&Val::F(0.0)));
        // base_weight 0.5: Principled's base colour is Mix scaled by it
        let bc = g.rels.iter().find(|r| r.dst == "/m/surf" && r.input == "base_color").unwrap().src.clone();
        let bc = g.node(&bc).unwrap();
        assert_eq!(bc.id, "cycles_vector_math");
        assert_eq!(bc.params.get("scale"), Some(&Val::F(0.5)));
        assert_eq!(wired(&g, &bc.path, "vector1"), Some(("cycles_mix".into(), "result".into())));
    }

    /// Every node kind the lowering makes is one Luna's SVM runs: each maps to an SVM_* opcode that svm.slang
    /// defines (so a kind the compiler can't take can't slip in unseen).
    #[test]
    fn every_lowered_kind_is_an_svm_opcode() {
        let svm = include_str!("../shaders/svm.slang");
        for (kind, op) in SVM_OPS {
            assert!(svm.contains(&format!("static const uint {op} ")), "{kind}: {op} is not in svm.slang");
        }
        let src = "\
N /m/surf ND_standard_surface_surfaceshader
N /m/c ND_checkerboard_color3
N /m/w ND_worleynoise3d_float
N /m/p ND_power_color3
N /m/rl ND_ramplr_color3
N /m/cl ND_clamp_vector3
N /m/f ND_fractal3d_color3
N /m/b ND_bump_vector3
N /m/sm ND_smoothstep_float
R /m/c out /m/p in1
R /m/p out /m/rl valuel
R /m/f out /m/rl valuer
R /m/rl out /m/cl in
R /m/cl out /m/surf base_color
R /m/w out /m/sm in
R /m/sm out /m/b height
R /m/b out /m/surf normal
P /m/surf opacity v 0.5 0.5 0.5
T /m/surf
";
        let g = lower(&Graph::parse(src));
        for n in &g.nodes {
            assert!(SVM_OPS.iter().any(|(k, _)| *k == n.id), "{} ({}) has no SVM opcode", n.id, n.path);
        }
        assert_eq!(g.node("/m/surf").unwrap().params.get("alpha"), Some(&Val::F(0.5)));
        assert_eq!(wired(&g, "/m/surf", "normal"), Some(("cycles_bump".into(), "normal".into())));
        assert_eq!(wired(&g, "/m/b", "height"), Some(("cycles_map_range".into(), "result".into())));
        assert!(g.notes.is_empty(), "{:?}", g.notes);
    }

    /// OpenPBR 1.1's coat darkening, coat anisotropy and transmission scatter reach Principled as Rostrum's own inputs
    /// (material.cpp reads them); the specular anisotropy takes the spec's alpha mapping (c = a / 0.9, roughness x
    /// (2 (1 - a) / (1 + (1 - a)^2))^(1/4)); unset unitless inputs take the spec's defaults (roughness 0.3, coat IOR 1.6).
    #[test]
    fn openpbr_coat_scatter_and_anisotropy_follow_the_spec() {
        let src = "\
N /m/surf ND_open_pbr_surface_surfaceshader
P /m/surf coat_darkening f 0.25
P /m/surf coat_roughness_anisotropy f 0.5
P /m/surf transmission_scatter v 0.2 0.4 0.6
P /m/surf transmission_scatter_anisotropy f 0.3
P /m/surf specular_roughness f 0.4
P /m/surf specular_roughness_anisotropy f 0.5
T /m/surf
";
        let g = lower(&Graph::parse(src));
        let s = g.node("/m/surf").unwrap();
        assert_eq!(s.params.get("coat_darkening"), Some(&Val::F(0.25)));
        assert_eq!(s.params.get("coat_roughness_anisotropy"), Some(&Val::F(0.5)));
        assert_eq!(s.params.get("transmission_scatter"), Some(&Val::V(vec![0.2, 0.4, 0.6])));
        assert_eq!(s.params.get("transmission_scatter_anisotropy"), Some(&Val::F(0.3)));
        assert_eq!(s.params.get("coat_ior"), Some(&Val::F(1.6)));
        // a = 0.5: c = 0.5 / 0.9; k = (2 * 0.5 / 1.25)^(1/4) = 0.8^(1/4)
        let Some(Val::F(c)) = s.params.get("anisotropic") else { panic!("no anisotropic") };
        assert!((c - 0.5 / 0.9).abs() < 1e-6);
        let Some(Val::F(r)) = s.params.get("roughness") else { panic!("no roughness") };
        assert!((r - 0.4 * 0.8f32.powf(0.25)).abs() < 1e-6, "{r}");
        // the same areas: Luna's alpha'^2 = OpenPBR's alpha_t alpha_b, and the same ratio 1 - 0.9 c = 1 - a
        let (at, ab) = (0.16 * (2.0f32 / 1.25).sqrt(), 0.5 * 0.16 * (2.0f32 / 1.25).sqrt());
        assert!(((r * r) * (r * r) - at * ab).abs() < 1e-6);
        assert!(((1.0 - 0.9 * c) - ab / at).abs() < 1e-6);
        assert!(g.notes.is_empty(), "{:?}", g.notes);
        // unset: the spec's default roughness 0.3
        let plain = lower(&Graph::parse("N /m/s ND_open_pbr_surface_surfaceshader\nT /m/s\n"));
        assert_eq!(plain.node("/m/s").unwrap().params.get("roughness"), Some(&Val::F(0.3)));
    }

    /// OpenPBR's centimetre lengths reach Principled in scene units: `U` = scene units per centimetre (0.01 / the
    /// stage's metersPerUnit; absent = metres); a wired depth goes through a multiply; an unset radius is 1 cm.
    #[test]
    fn openpbr_lengths_are_centimetres_in_scene_units() {
        let src = "N /m/s ND_open_pbr_surface_surfaceshader\nP /m/s transmission_depth f 2\nT /m/s\n";
        // a stage in metres (no U, or U 0.01): 2 cm = 0.02; the unset radius 1 cm = 0.01
        for text in [src.to_string(), format!("{src}U 0.01\n")] {
            let g = lower(&Graph::parse(&text));
            let s = g.node("/m/s").unwrap();
            let Some(Val::F(d)) = s.params.get("absorption_distance") else { panic!("no depth") };
            assert!((d - 0.02).abs() < 1e-7, "{d}");
            let Some(Val::F(r)) = s.params.get("subsurface_scale") else { panic!("no radius") };
            assert!((r - 0.01).abs() < 1e-7, "{r}");
        }
        // a stage in centimetres (metersPerUnit 0.01): U 1, the values as authored
        let g = lower(&Graph::parse(&format!("{src}U 1\n")));
        assert_eq!(g.node("/m/s").unwrap().params.get("absorption_distance"), Some(&Val::F(2.0)));
        // a wired depth: through a multiply by U
        let wired = "N /m/s ND_open_pbr_surface_surfaceshader\nN /m/d ND_constant_float\nP /m/d value f 3\n\
R /m/d out /m/s transmission_depth\nT /m/s\nU 0.01\n";
        let g = lower(&Graph::parse(wired));
        let r = g.rels.iter().find(|r| r.dst == "/m/s" && r.input == "absorption_distance").unwrap();
        let m = g.node(&r.src).unwrap();
        assert_eq!(m.params.get("math_type"), Some(&Val::S("multiply".into())));
        assert_eq!(m.params.get("value2"), Some(&Val::F(0.01)));
        assert!(g.rels.iter().any(|x| x.dst == m.path && x.input == "value1" && x.src == "/m/d"));
        // Standard Surface's lengths are scene units: untouched unless an input authors a unit
        let g =
            lower(&Graph::parse("N /m/s ND_standard_surface_surfaceshader\nP /m/s transmission_depth f 2\nT /m/s\n"));
        assert_eq!(g.node("/m/s").unwrap().params.get("absorption_distance"), Some(&Val::F(2.0)));
        // authored unit="meter": U = unit_in_metres / metersPerUnit (1.0 on a metre stage, 100.0 on a cm stage)
        let metered = "N /m/s ND_open_pbr_surface_surfaceshader\nP /m/s transmission_depth f 2\n\
P /m/s subsurface_radius f 0.5\nD /m/s transmission_depth meter\nD /m/s subsurface_radius meter\nT /m/s\n";
        let g = lower(&Graph::parse(&format!("{metered}U 0.01\n")));
        assert_eq!(g.node("/m/s").unwrap().params.get("absorption_distance"), Some(&Val::F(2.0)));
        assert_eq!(g.node("/m/s").unwrap().params.get("subsurface_scale"), Some(&Val::F(0.5)));
        let g = lower(&Graph::parse(&format!("{metered}U 1\n")));
        assert_eq!(g.node("/m/s").unwrap().params.get("absorption_distance"), Some(&Val::F(200.0)));
        assert_eq!(g.node("/m/s").unwrap().params.get("subsurface_scale"), Some(&Val::F(50.0)));
        // Standard Surface with authored unit="meter" on a cm stage: converted to cm scene units
        let ss_metered = "N /m/s ND_standard_surface_surfaceshader\nP /m/s transmission_depth f 2\n\
D /m/s transmission_depth meter\nT /m/s\nU 1\n";
        let g = lower(&Graph::parse(ss_metered));
        assert_eq!(g.node("/m/s").unwrap().params.get("absorption_distance"), Some(&Val::F(200.0)));
    }

    /// What has no twin is said, and the rest still lowers; a graph with no MaterialX surface is left as it is;
    /// the lines read back what they wrote.
    #[test]
    fn unknown_nodes_are_said_and_lines_round_trip() {
        let src = "\
N /m/surf ND_standard_surface_surfaceshader
N /m/odd ND_blackbody_color3
P /m/surf coat_affect_color f 0.5
R /m/odd out /m/surf base_color
T /m/surf
";
        let g = lower(&Graph::parse(src));
        assert!(g.notes.iter().any(|n| n.contains("ND_blackbody_color3")), "{:?}", g.notes);
        assert!(g.notes.iter().any(|n| n.contains("coat_affect_color")), "{:?}", g.notes);
        assert!(wired(&g, "/m/surf", "base_color").is_none());
        assert_eq!(Graph::parse(&g.write()), g);
        let cycles = Graph::parse("N /c/p cycles_principled_bsdf\nT /c/p\n");
        assert_eq!(lower(&cycles), cycles);
        assert_eq!(category("ND_multiply_vector3FA"), Some(("multiply", "vector3FA".into())));
        assert_eq!(category("ND_tiledimage_color3"), Some(("tiledimage", "color3".into())));
        assert_eq!(category("cycles_math"), None);
    }

    #[test]
    fn geompropvalue_lowers_to_cycles_attribute() {
        assert_eq!(category("ND_geompropvalue_float"), Some(("geompropvalue", "float".into())));
        let src = "\
N /m/surf ND_open_pbr_surface_surfaceshader
N /m/foam ND_geompropvalue_float
P /m/foam geomprop s foam
R /m/foam out /m/surf emission_luminance
N /m/col ND_geompropvalue_color3
P /m/col geomprop s vertexTint
R /m/col out /m/surf base_color
T /m/surf
";
        let g = lower(&Graph::parse(src));
        let foam = g.node("/m/foam").unwrap();
        assert_eq!(foam.id, "cycles_attribute");
        assert_eq!(foam.params.get("attribute"), Some(&Val::S("foam".into())));
        assert!(g.rels.iter().any(|r| r.src == "/m/foam" && r.out == "fac"));
        assert_eq!(wired(&g, "/m/surf", "emission_strength"), Some(("cycles_attribute".into(), "fac".into())));
        let col = g.node("/m/col").unwrap();
        assert_eq!(col.id, "cycles_attribute");
        assert_eq!(col.params.get("attribute"), Some(&Val::S("vertexTint".into())));
        assert!(g.rels.iter().any(|r| r.src == "/m/col" && r.out == "color"));
        assert_eq!(wired(&g, "/m/surf", "base_color"), Some(("cycles_attribute".into(), "color".into())));
        assert!(g.notes.is_empty(), "{:?}", g.notes);
    }
}
