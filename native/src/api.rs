//! What Python sees.

use crate::bake::{Light, REACH};
use crate::brush::{Color, Material};
use crate::reduce::Reducer;
use crate::shape::{Curve, Kind, Solid, Value};
use crate::trace::directions;
use crate::tree::*;
use crate::{fill, mesh, paint};
use glam::{IVec3, Mat3, Vec2, Vec3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cell::Cell;
use std::sync::{Arc, RwLock};

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

type Rows<'py> = Bound<'py, PyArray2<f32>>;
type Three = [f32; 3];

fn bad(text: impl Into<String>) -> PyErr {
    PyValueError::new_err(text.into())
}

fn rows<'py, const N: usize, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<[T; N]>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let count = data.len();
    data.into_flattened().into_pyarray(py).reshape([count, N])
}

fn vectors(a: &PyReadonlyArray2<f32>) -> PyResult<Vec<Vec3>> {
    if a.as_array().ncols() != 3 {
        return Err(bad("Expected points as rows of three numbers"));
    }
    Ok(a.as_array().rows().into_iter().map(|r| Vec3::new(r[0], r[1], r[2])).collect())
}

fn pairs(a: &PyReadonlyArray2<f32>) -> PyResult<Vec<Vec2>> {
    if a.as_array().ncols() != 2 {
        return Err(bad("Expected UVs as rows of two numbers"));
    }
    Ok(a.as_array().rows().into_iter().map(|r| Vec2::new(r[0], r[1])).collect())
}

fn triangles(a: &PyReadonlyArray2<u32>, points: usize) -> PyResult<Vec<[u32; 3]>> {
    let a = a.as_array();
    if a.ncols() != 3 || a.iter().any(|v| *v as usize >= points) {
        return Err(bad("Triangles must be rows of three point numbers"));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
}

fn matrix(m: [Three; 3]) -> Mat3 {
    // The rows are the axes.
    Mat3::from_cols_array_2d(&m).transpose()
}

pub fn call_field(py: Python, field: &Py<PyAny>, points: &[Vec3]) -> PyResult<Vec<Value>> {
    let rows = rows(py, points.iter().map(|p| p.to_array()).collect())?;
    let result = field.bind(py).call1((rows,))?;
    let numpy = py.import("numpy")?;
    let read = |v: &Bound<PyAny>| -> PyResult<Vec<f32>> {
        let v = numpy.call_method1("asarray", (v, "float32"))?;
        let v = numpy.call_method1("broadcast_to", (v, (points.len(),)))?;
        let v = numpy.call_method1("ascontiguousarray", (v,))?;
        Ok(v.extract::<PyReadonlyArray1<f32>>()?.as_slice()?.to_vec())
    };
    if let Ok((d, shade)) = result.extract::<(Bound<PyAny>, Bound<PyAny>)>() {
        return Ok(read(&d)?.into_iter().zip(read(&shade)?).collect());
    }
    Ok(read(&result)?.into_iter().map(|d| (d, 0.0)).collect())
}

/// A solid. Call it with points to get distances, negative inside, and shades. `low` and `high` are its box.
#[pyclass(frozen, subclass, module = "palette.mesh._native")]
struct Shape(Arc<Solid>);

impl Shape {
    fn of(low: Vec3, high: Vec3, kind: Kind) -> Self {
        Shape(Arc::new(Solid { low, high, kind }))
    }
}

#[pymethods]
impl Shape {
    /// `field(points)` returns distances, or distances and shades.
    #[new]
    fn new(low: Three, high: Three, field: Py<PyAny>) -> Self {
        Self::of(low.into(), high.into(), Kind::Custom(field))
    }

    #[getter]
    fn low<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.0.low.to_array().to_vec().into_pyarray(py)
    }

    #[getter]
    fn high<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.0.high.to_array().to_vec().into_pyarray(py)
    }

    fn __call__<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<f32>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let points = vectors(&points)?;
        let values = py.detach(|| self.0.eval(&points))?;
        let (d, shade): (Vec<f32>, Vec<f32>) = values.into_iter().unzip();
        Ok((d.into_pyarray(py), shade.into_pyarray(py)))
    }

    /// The same on the other side, x to -x.
    fn mirrored(&self) -> Self {
        let (a, b) = (self.0.low, self.0.high);
        Self::of(Vec3::new(-b.x, a.y, a.z), Vec3::new(-a.x, b.y, b.z), Kind::Mirrored(self.0.clone()))
    }

    /// This shape without another one.
    #[pyo3(signature = (other, blend = 0.0))]
    fn carved(&self, other: &Shape, blend: f32) -> Self {
        Self::of(self.0.low, self.0.high, Kind::Carved { a: self.0.clone(), b: other.0.clone(), blend })
    }

    /// Only the part of this shape inside another one.
    fn limited(&self, other: &Shape) -> Self {
        let (a, b) = (self.0.clone(), other.0.clone());
        Self::of(a.low.max(b.low), a.high.min(b.high), Kind::Limited { a, b })
    }
}

#[pyfunction]
fn ball(center: Three, radii: Three, axes: Option<[Three; 3]>) -> Shape {
    let (center, radii) = (Vec3::from(center), Vec3::from(radii));
    let reach = if axes.is_some() { Vec3::splat(radii.max_element()) } else { radii };
    let turn = axes.map_or(Mat3::IDENTITY, matrix);
    Shape::of(center - reach, center + reach, Kind::Ball { center, radii, turn })
}

#[pyfunction]
fn block(center: Three, half: Three, edge: f32, axes: Option<[Three; 3]>) -> Shape {
    let (center, half) = (Vec3::from(center), Vec3::from(half));
    let turn = axes.map_or(Mat3::IDENTITY, matrix);
    let t = turn.transpose();
    let reach = t.x_axis.abs() * half.x + t.y_axis.abs() * half.y + t.z_axis.abs() * half.z;
    Shape::of(center - reach, center + reach, Kind::Block { center, half, edge, turn })
}

#[pyfunction]
fn disc(center: Three, axes: [Three; 3], radius: f32, half: f32, edge: f32) -> Shape {
    let (center, reach) = (Vec3::from(center), Vec3::splat(radius.hypot(half)));
    Shape::of(center - reach, center + reach, Kind::Disc { center, turn: matrix(axes), radius, half, edge })
}

#[pyfunction]
fn ring(center: Three, axes: [Three; 3], radius: f32, thick: f32, stretch: f32) -> Shape {
    let (center, reach) = (Vec3::from(center), Vec3::splat(radius + thick + stretch));
    Shape::of(center - reach, center + reach, Kind::Ring { center, turn: matrix(axes), radius, thick, stretch })
}

/// Points, t, way, across and up of a `Path`, and its length.
type Way<'py> = (
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray1<'py, f32>,
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray2<'py, f32>,
    PyReadonlyArray2<'py, f32>,
    f32,
);

fn curve(w: &Way) -> PyResult<(Curve, Vec3, Vec3)> {
    let c = Curve {
        points: vectors(&w.0)?,
        t: w.1.as_array().to_vec(),
        way: vectors(&w.2)?,
        across: vectors(&w.3)?,
        up: vectors(&w.4)?,
        length: w.5,
    };
    if c.points.is_empty() || [c.t.len(), c.way.len(), c.across.len(), c.up.len()].iter().any(|n| *n != c.points.len())
    {
        return Err(bad("A path needs the same number of points and directions"));
    }
    let (low, high) = c.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &p| (a.min(p), b.max(p)));
    Ok((c, low, high))
}

#[pyfunction]
fn tube(path: Way, radius: Vec<f32>, flat: f32, strands: f32, depth: f32, twist: f32) -> PyResult<Shape> {
    let (curve, low, high) = curve(&path)?;
    let widest = radius.iter().copied().fold(0.0, f32::max) * flat.max(1.0);
    Ok(Shape::of(low - widest, high + widest, Kind::Tube { curve, radius, flat, strands, depth, twist }))
}

#[pyfunction]
fn braid(paths: Vec<Way>, width: Vec<f32>, mean: f32) -> PyResult<Shape> {
    let (mut strands, mut low, mut high) = (vec![], Vec3::MAX, Vec3::MIN);
    for path in &paths {
        let (c, a, b) = curve(path)?;
        strands.push(c);
        (low, high) = (low.min(a), high.max(b));
    }
    let pad = width.iter().copied().fold(0.0, f32::max) * 0.4;
    Ok(Shape::of(low - pad, high + pad, Kind::Braid { strands, width, mean }))
}

#[pyfunction]
fn join(shapes: Vec<PyRef<Shape>>, blend: f32) -> PyResult<Shape> {
    let parts: Vec<_> = shapes.iter().map(|s| s.0.clone()).collect();
    if parts.is_empty() {
        return Err(bad("There is nothing to join"));
    }
    let low = parts.iter().fold(Vec3::MAX, |a, s| a.min(s.low));
    let high = parts.iter().fold(Vec3::MIN, |a, s| a.max(s.high));
    Ok(Shape::of(low, high, Kind::Join { parts, blend }))
}

/// The paint of a textured mesh, to look up by place.
#[pyclass(frozen, module = "palette.mesh._native")]
struct Paint(Arc<paint::Paint>);

#[pymethods]
impl Paint {
    #[new]
    fn new(
        points: PyReadonlyArray2<f32>,
        uv: PyReadonlyArray2<f32>,
        faces: PyReadonlyArray2<u32>,
        image: PyReadonlyArray3<u8>,
    ) -> PyResult<Self> {
        let (points, uv) = (vectors(&points)?, pairs(&uv)?);
        let (height, width, channels) = image.as_array().dim();
        if channels != 3 || width * height == 0 || uv.len() != points.len() {
            return Err(bad("Expected an RGB picture and one UV for each point"));
        }
        let faces = triangles(&faces, points.len())?;
        let image = image.as_array().iter().copied().collect();
        Ok(Paint(Arc::new(paint::Paint::new(&points, &uv, &faces, image, width, height))))
    }

    fn __call__<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<f32>) -> PyResult<Rows<'py>> {
        let points = vectors(&points)?;
        rows(py, py.detach(|| points.par_iter().map(|&p| self.0.color(p).to_array()).collect()))
    }
}

/// The octree. `palette.mesh.voxels.Voxels` is what recipes use.
#[pyclass(frozen, subclass, module = "palette.mesh._native")]
struct Octree(RwLock<Tree>);

impl Octree {
    fn read<T: Send>(&self, py: Python, work: impl FnOnce(&Tree) -> T + Send) -> T {
        self.idle();
        py.detach(|| work(&self.0.read().unwrap()))
    }

    fn write<T: Send>(&self, py: Python, work: impl FnOnce(&mut Tree) -> T + Send) -> T {
        self.idle();
        BUSY.set(true);
        struct Done;
        impl Drop for Done {
            fn drop(&mut self) {
                BUSY.set(false);
            }
        }
        let _done = Done;
        py.detach(|| work(&mut self.0.write().unwrap()))
    }

    /// The field of a custom shape runs while the voxels change. It would wait for itself forever.
    fn idle(&self) {
        assert!(!BUSY.get(), "A custom shape must not use the voxels it is added to");
    }

    fn check(&self, slots: &[u32], values: usize, each: usize) -> PyResult<()> {
        let tree = self.0.read().unwrap();
        if slots.iter().any(|&s| tree.bricks.get(s as usize).is_none_or(|b| b.is_none())) {
            return Err(bad("These bricks are gone"));
        }
        if values != slots.len() * each {
            return Err(bad("There must be one value for each sample"));
        }
        Ok(())
    }
}

/// Values of every sample of some bricks, one after the other.
fn gather<T: Send>(tree: &Tree, slots: &[u32], value: impl Fn(&Brick, usize) -> T + Sync) -> Vec<T> {
    slots
        .par_iter()
        .flat_map_iter(|&s| {
            let b = tree.brick(s as i32);
            let value = &value;
            (0..COUNT).map(move |i| value(b, i))
        })
        .collect()
}

fn solids(p: Three) -> Vec3 {
    p.into()
}

#[pymethods]
impl Octree {
    #[new]
    fn new() -> Self {
        Octree(RwLock::new(Tree::default()))
    }

    #[staticmethod]
    fn load(py: Python, path: &str) -> PyResult<Self> {
        let tree = py.detach(|| Tree::load(path)).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
        Ok(Octree(RwLock::new(tree)))
    }

    fn save(&self, py: Python, path: &str) -> PyResult<()> {
        self.read(py, |t| t.save(path)).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))
    }

    /// Fill it from surface points: see `fill::fill`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn fill(
        py: Python,
        points: PyReadonlyArray2<f32>,
        normals: PyReadonlyArray2<f32>,
        boxes: PyReadonlyArray1<u32>,
        inside: PyReadonlyArray1<bool>,
        centers: PyReadonlyArray1<bool>,
        cell: f32,
    ) -> PyResult<Self> {
        let (points, normals) = (vectors(&points)?, vectors(&normals)?);
        let (boxes, inside, centers) = (boxes.as_slice()?, inside.as_slice()?, centers.as_slice()?);
        let all = (TOP * TOP * TOP) as usize;
        if points.len() != normals.len()
            || centers.len() != all
            || inside.len() != boxes.len() * COUNT
            || boxes.iter().any(|b| *b as usize >= all)
            || boxes.windows(2).any(|b| b[0] >= b[1])
        {
            return Err(bad("The surface and the solid do not fit"));
        }
        let tree = py.detach(|| fill::fill(&points, &normals, boxes, inside, centers, cell));
        Ok(Octree(RwLock::new(tree)))
    }

    fn memory(&self, py: Python) -> usize {
        self.read(py, |t| t.memory())
    }

    /// How many bricks there are at each level.
    fn levels(&self, py: Python) -> Vec<usize> {
        self.read(py, |t| (0..LEVELS).map(|l| t.bricks.iter().flatten().filter(|b| b.level == l).count()).collect())
    }

    fn ensure(&self, py: Python, shape: &Shape, level: i32) -> PyResult<()> {
        self.write(py, |t| t.ensure(&shape.0, level.clamp(0, LEVELS - 1), None))
    }

    /// Join (`sign` 1) or remove (-1) a solid. Gives the bricks it changed, and with `keep` how much of each
    /// sample is new and its shade.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, level, blend, sign, rgb, dark, metal, rough, keep))]
    fn combine<'py>(
        &self,
        py: Python<'py>,
        shape: &Shape,
        level: i32,
        blend: f32,
        sign: f32,
        rgb: Option<Three>,
        dark: Option<Three>,
        metal: f32,
        rough: f32,
        keep: bool,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let material = Material { metal: Some(metal), rough: Some(rough) };
        let (slots, share, shade) = self.write(py, |t| -> PyResult<_> {
            t.ensure(&shape.0, level.clamp(0, LEVELS - 1), Some(if sign > 0.0 { INSIDE } else { OUTSIDE }))?;
            let slots = t.touched(&shape.0, blend)?;
            let (share, shade) = t.combine(&shape.0, &slots, blend, sign, rgb.map(|c| (c, dark, material)), keep)?;
            Ok((slots, share, shade))
        })?;
        Ok((slots.into_pyarray(py), share.into_pyarray(py), shade.into_pyarray(py)))
    }

    /// The bricks in a box, or with `near` only those whose surface is closer than that.
    #[pyo3(signature = (low, high, near = None))]
    fn reached<'py>(&self, py: Python<'py>, low: Three, high: Three, near: Option<f32>) -> Bound<'py, PyArray1<u32>> {
        let slots = self.read(py, |t| {
            let mut slots = t.reached(solids(low), solids(high));
            if let Some(near) = near {
                slots.retain(|&s| t.brick(s as i32).nearest() < near);
            }
            slots
        });
        slots.into_pyarray(py)
    }

    fn positions<'py>(&self, py: Python<'py>, slots: Vec<u32>) -> PyResult<Rows<'py>> {
        self.check(&slots, 0, 0)?;
        rows(py, self.read(py, |t| gather(t, &slots, |b, i| b.point(i).to_array())))
    }

    /// `layer` is rgb, distance, relief, edit, metal or rough.
    fn layer<'py>(&self, py: Python<'py>, slots: Vec<u32>, layer: &str) -> PyResult<Bound<'py, PyAny>> {
        self.check(&slots, 0, 0)?;
        if layer == "rgb" {
            return Ok(rows(py, self.read(py, |t| gather(t, &slots, |b, i| b.rgb.get(i).map(|v| v as f32 / 255.0))))?
                .into_any());
        }
        let value: fn(&Brick, usize) -> f32 = match layer {
            "distance" => |b, i| unpack(b.dist[i]),
            "relief" => |b, i| unpack(b.relief.get(i)),
            "edit" => |b, i| b.edit.get(i) as f32 / 255.0,
            "metal" => |b, i| b.metal.get(i) as f32 / 255.0,
            "rough" => |b, i| b.rough.get(i) as f32 / 255.0,
            _ => return Err(bad(format!("There is no layer {layer}"))),
        };
        Ok(self.read(py, |t| gather(t, &slots, value)).into_pyarray(py).into_any())
    }

    fn normals<'py>(&self, py: Python<'py>, slots: Vec<u32>) -> PyResult<Rows<'py>> {
        self.check(&slots, 0, 0)?;
        rows(py, self.read(py, |t| gather(t, &slots, |b, i| t.slope(b.point(i), false).normalize_or_zero().to_array())))
    }

    fn within<'py>(&self, py: Python<'py>, slots: Vec<u32>, shape: &Shape) -> PyResult<Bound<'py, PyArray1<f32>>> {
        self.check(&slots, 0, 0)?;
        Ok(self.read(py, |t| t.within(&slots, &shape.0))?.into_pyarray(py))
    }

    /// `rgb` is one color, or one for each sample, 0-255.
    #[pyo3(signature = (slots, share, rgb = None, metal = None, rough = None))]
    fn cover(
        &self,
        py: Python,
        slots: Vec<u32>,
        share: PyReadonlyArray1<f32>,
        rgb: Option<PyReadonlyArray1<f32>>,
        metal: Option<f32>,
        rough: Option<f32>,
    ) -> PyResult<()> {
        let share = share.as_slice()?;
        self.check(&slots, share.len(), COUNT)?;
        let color = match &rgb {
            None => None,
            Some(c) => match c.as_slice()? {
                &[r, g, b] => Some(Color::One([r, g, b])),
                all if all.len() == 3 * share.len() => Some(Color::Each(all)),
                _ => return Err(bad("There must be one color, or one for each sample")),
            },
        };
        self.write(py, |t| t.paint(&slots, share, color, Material { metal, rough }));
        Ok(())
    }

    fn swell(&self, py: Python, slots: Vec<u32>, height: PyReadonlyArray1<f32>, relief: bool) -> PyResult<()> {
        let height = height.as_slice()?;
        self.check(&slots, height.len(), COUNT)?;
        self.write(py, |t| t.swell(&slots, height, relief));
        Ok(())
    }

    fn smooth(&self, py: Python, slots: Vec<u32>, share: PyReadonlyArray1<f32>, rounds: usize) -> PyResult<()> {
        let share = share.as_slice()?;
        self.check(&slots, share.len(), COUNT)?;
        self.write(py, |t| t.smooth(&slots, share, rounds));
        Ok(())
    }

    /// Make the samples that bricks share equal.
    fn join(&self, py: Python) {
        self.write(py, |t| {
            let slots = t.slots();
            t.join(&slots)
        })
    }

    /// Forget the bricks that new solids have buried.
    fn prune(&self, py: Python) {
        self.write(py, |t| t.prune())
    }

    fn distance<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let points = vectors(&points)?;
        Ok(self.read(py, |t| points.par_iter().map(|&p| t.field(p, false)).collect::<Vec<_>>()).into_pyarray(py))
    }

    /// How far along each ray the surface is, or infinity.
    fn rays<'py>(
        &self,
        py: Python<'py>,
        starts: PyReadonlyArray2<f32>,
        ways: PyReadonlyArray2<f32>,
        reach: f32,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (starts, ways) = (vectors(&starts)?, vectors(&ways)?);
        if starts.len() != ways.len() {
            return Err(bad("There must be one direction for each start"));
        }
        let far = self.read(py, |t| {
            starts
                .par_iter()
                .zip(&ways)
                .map(|(&p, &w)| t.ray(p, w.normalize_or_zero(), reach, false, false).unwrap_or(f32::INFINITY))
                .collect::<Vec<_>>()
        });
        Ok(far.into_pyarray(py))
    }

    /// Colors, 0-1, metalness and roughness at places.
    fn colors<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<f32>,
    ) -> PyResult<(Rows<'py>, Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<f32>>)> {
        let points = vectors(&points)?;
        let (rgb, (metal, rough)): (Vec<Three>, (Vec<f32>, Vec<f32>)) = self.read(py, |t| {
            points
                .par_iter()
                .map(|&p| {
                    let (metal, rough) =
                        t.spot(p).map_or((0.0, 0.8), |s| (s.share(&s.brick.metal), s.share(&s.brick.rough)));
                    (t.color(p).to_array(), (metal, rough))
                })
                .unzip()
        });
        Ok((rows(py, rgb)?, metal.into_pyarray(py), rough.into_pyarray(py)))
    }

    /// Use a paint wherever nothing was painted here. With `fresh` the voxels also start from its colors.
    fn dress(&self, py: Python, paint: &Paint, fresh: bool) {
        self.write(py, |t| {
            t.paint = Some(paint.0.clone());
            if fresh {
                let slots = t.slots();
                t.tint(&slots);
            }
        })
    }

    /// How open places are to the light, 0-1.
    fn openness<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<f32>,
        normals: PyReadonlyArray2<f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let (points, normals) = (vectors(&points)?, vectors(&normals)?);
        if points.len() != normals.len() {
            return Err(bad("There must be one normal for each point"));
        }
        let ways = directions(96);
        let open = self.read(py, |t| {
            points
                .par_iter()
                .zip(&normals)
                .map(|(&p, &n)| t.openness(t.onto(p, n, REACH), n, &ways))
                .collect::<Vec<_>>()
        });
        Ok(open.into_pyarray(py))
    }

    /// An orthographic RGB picture. `axes` are right, up and toward the viewer.
    #[pyo3(signature = (center, axes, span, size, clay = false))]
    #[allow(clippy::too_many_arguments)]
    fn picture<'py>(
        &self,
        py: Python<'py>,
        center: Three,
        axes: [Three; 3],
        span: f32,
        size: usize,
        clay: bool,
    ) -> PyResult<Bound<'py, numpy::PyArray3<u8>>> {
        let image = self.read(py, |t| t.picture(center.into(), Mat3::from_cols_array_2d(&axes), span, size, clay));
        image.into_pyarray(py).reshape([size, size, 3])
    }

    /// Points, normals and triangles. With `relief` the fine relief too. Pieces with fewer than `least`
    /// triangles are left out.
    #[pyo3(signature = (relief = false, least = 0))]
    fn mesh<'py>(
        &self,
        py: Python<'py>,
        relief: bool,
        least: usize,
    ) -> PyResult<(Rows<'py>, Rows<'py>, Bound<'py, PyArray2<u32>>)> {
        let (m, normals): (mesh::Mesh, _) = self.write(py, |t| {
            let slots = t.slots();
            t.join(&slots);
            let mut m = t.mesh(relief);
            if least > 0 {
                m = m.without_crumbs(least);
            }
            let normals = m.normals();
            (m, normals)
        });
        Ok((rows(py, m.points)?, rows(py, normals)?, rows(py, m.faces)?))
    }

    /// The level of the voxels at places.
    fn level<'py>(&self, py: Python<'py>, points: PyReadonlyArray2<f32>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let points = vectors(&points)?;
        Ok(self
            .read(py, |t| {
                points.par_iter().map(|&p| t.locate(((p + BOUND) / UNIT).as_ivec3()).level).collect::<Vec<_>>()
            })
            .into_pyarray(py))
    }

    /// Points moved onto the surface along their normals, and the normals there.
    fn onto<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<f32>,
        normals: PyReadonlyArray2<f32>,
        reach: f32,
    ) -> PyResult<(Rows<'py>, Rows<'py>)> {
        let (points, normals) = (vectors(&points)?, vectors(&normals)?);
        if points.len() != normals.len() {
            return Err(bad("There must be one normal for each point"));
        }
        let (a, b): (Vec<Three>, Vec<Three>) = self.read(py, |t| {
            points
                .par_iter()
                .zip(&normals)
                .map(|(&p, &n)| {
                    let q = t.onto(p, n, reach);
                    let up = t.slope(q, false).normalize_or(n);
                    (q.to_array(), if up.dot(n) > 0.0 { up } else { n }.to_array())
                })
                .unzip()
        });
        Ok((rows(py, a)?, rows(py, b)?))
    }

    /// Color and normal map of `size`, and occlusion, roughness and metalness of half that, for a light mesh.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn maps<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<f32>,
        normals: PyReadonlyArray2<f32>,
        tangents: PyReadonlyArray2<f32>,
        uv: PyReadonlyArray2<f32>,
        faces: PyReadonlyArray2<u32>,
        size: usize,
        reach: f32,
    ) -> PyResult<(Bound<'py, numpy::PyArray3<u8>>, Bound<'py, numpy::PyArray3<u8>>, Bound<'py, numpy::PyArray3<u8>>)>
    {
        let (points, normals, tangents, uv) = (vectors(&points)?, vectors(&normals)?, vectors(&tangents)?, pairs(&uv)?);
        if [normals.len(), tangents.len(), uv.len()].iter().any(|n| *n != points.len()) || size < 2 || size % 2 == 1 {
            return Err(bad("Every point needs a normal, a tangent and a UV, and the size must be even"));
        }
        let faces = triangles(&faces, points.len())?;
        let light = Light { points: &points, normals: &normals, tangents: &tangents, uv: &uv, faces: &faces };
        let (rgb, bumps, orm) = self.read(py, |t| t.maps(&light, size, reach));
        Ok((
            rgb.into_pyarray(py).reshape([size, size, 3])?,
            bumps.into_pyarray(py).reshape([size, size, 3])?,
            orm.into_pyarray(py).reshape([size / 2, size / 2, 3])?,
        ))
    }
}

/// A smaller mesh for each of `goals`, a falling list of triangle counts, with its error. `longest` limits the
/// edges of each. At `weight` 2, half the error is allowed.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn reduce<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<f32>,
    faces: PyReadonlyArray2<u32>,
    weight: PyReadonlyArray1<f32>,
    goals: Vec<(usize, f64, bool)>,
) -> PyResult<Vec<(Rows<'py>, Bound<'py, PyArray2<u32>>, f32)>> {
    let points = vectors(&points)?;
    let (faces, weight) = (triangles(&faces, points.len())?, weight.as_slice()?);
    if weight.len() != points.len() {
        return Err(bad("There must be one weight for each point"));
    }
    let done = py.detach(|| {
        let mut r = Reducer::new(&points, faces, weight);
        goals.into_iter().map(|(goal, longest, loose)| r.reduce(goal, longest, loose)).collect::<Vec<_>>()
    });
    done.into_iter().map(|m| Ok((rows(py, m.points)?, rows(py, m.faces)?, m.error))).collect()
}

/// Which surface cells belong to pieces of at least `share` of the largest one.
#[pyfunction]
fn pieces<'py>(py: Python<'py>, cells: PyReadonlyArray2<i32>, share: f32) -> PyResult<Bound<'py, PyArray1<bool>>> {
    if cells.as_array().ncols() != 3 {
        return Err(bad("Expected cells as rows of three numbers"));
    }
    let cells: Vec<IVec3> = cells.as_array().rows().into_iter().map(|r| IVec3::new(r[0], r[1], r[2])).collect();
    Ok(py.detach(|| fill::pieces(&cells, share)).into_pyarray(py))
}

#[pymodule]
fn _native(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<Shape>()?;
    m.add_class::<Paint>()?;
    m.add_class::<Octree>()?;
    for f in [
        wrap_pyfunction!(ball, m)?,
        wrap_pyfunction!(block, m)?,
        wrap_pyfunction!(disc, m)?,
        wrap_pyfunction!(ring, m)?,
        wrap_pyfunction!(tube, m)?,
        wrap_pyfunction!(braid, m)?,
        wrap_pyfunction!(join, m)?,
        wrap_pyfunction!(pieces, m)?,
        wrap_pyfunction!(reduce, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
