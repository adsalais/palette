//! Solids for sculpting. Each gives the distance to its surface, negative inside, and a shade: 1 in its
//! grooves and 0 on its ridges.

use glam::{Mat3, Vec3};
use pyo3::prelude::*;
use std::sync::Arc;

pub type Value = (f32, f32);
/// Points are evaluated in groups of one brick, so that far parts can be skipped for all of them.
pub const GROUP: usize = 729;

/// A smooth curve as many short steps, with a direction and an outside at every step.
pub struct Curve {
    pub points: Vec<Vec3>,
    pub t: Vec<f32>,
    pub way: Vec<Vec3>,
    pub across: Vec<Vec3>,
    pub up: Vec<Vec3>,
    pub length: f32,
}

struct Local {
    t: f32,
    x: f32,
    y: f32,
    past: f32,
}

impl Curve {
    /// The steps that can be the nearest one for any point in a ball.
    fn candidates(&self, center: Vec3, radius: f32) -> Vec<u32> {
        let far: Vec<f32> = self.points.iter().map(|p| p.distance(center)).collect();
        let limit = far.iter().copied().fold(f32::MAX, f32::min) + 2.0 * radius + 1e-5;
        (0..far.len() as u32).filter(|&i| far[i as usize] <= limit).collect()
    }

    fn local(&self, p: Vec3, near: &[u32]) -> Local {
        let mut best = (f32::MAX, 0);
        for &i in near {
            let d = p.distance_squared(self.points[i as usize]);
            if d < best.0 {
                best = (d, i as usize);
            }
        }
        let i = best.1;
        let q = p - self.points[i];
        let along = q.dot(self.way[i]);
        let ends = (i == 0 && along < 0.0) || (i + 1 == self.points.len() && along > 0.0);
        Local {
            t: (self.t[i] + along / self.length).clamp(0.0, 1.0),
            x: q.dot(self.across[i]),
            y: q.dot(self.up[i]),
            past: if ends { along } else { 0.0 },
        }
    }
}

/// Values spread evenly from 0 to 1, interpolated.
fn profile(values: &[f32], t: f32) -> f32 {
    if values.len() == 1 {
        return values[0];
    }
    let x = t * (values.len() - 1) as f32;
    let i = (x as usize).min(values.len() - 2);
    values[i] + (values[i + 1] - values[i]) * (x - i as f32)
}

pub enum Kind {
    Ball {
        center: Vec3,
        radii: Vec3,
        turn: Mat3,
    },
    Block {
        center: Vec3,
        half: Vec3,
        edge: f32,
        turn: Mat3,
    },
    Disc {
        center: Vec3,
        turn: Mat3,
        radius: f32,
        half: f32,
        edge: f32,
    },
    Ring {
        center: Vec3,
        turn: Mat3,
        radius: f32,
        thick: f32,
        stretch: f32,
    },
    Tube {
        curve: Curve,
        radius: Vec<f32>,
        flat: f32,
        strands: f32,
        depth: f32,
        twist: f32,
    },
    Braid {
        strands: Vec<Curve>,
        width: Vec<f32>,
        mean: f32,
    },
    Join {
        parts: Vec<Arc<Solid>>,
        blend: f32,
    },
    Carved {
        a: Arc<Solid>,
        b: Arc<Solid>,
        blend: f32,
    },
    Limited {
        a: Arc<Solid>,
        b: Arc<Solid>,
    },
    Mirrored(Arc<Solid>),
    /// A Python function of an array of points.
    Custom(Py<PyAny>),
}

pub struct Solid {
    pub low: Vec3,
    pub high: Vec3,
    pub kind: Kind,
}

fn bounds(points: &[Vec3]) -> (Vec3, Vec3) {
    points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &p| (a.min(p), b.max(p)))
}

/// Distance to a box with rounded edges, from the distances to its sides.
fn rounded(q: Vec3, edge: f32) -> f32 {
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0) - edge
}

impl Solid {
    pub fn is_custom(&self) -> bool {
        match &self.kind {
            Kind::Custom(_) => true,
            Kind::Join { parts, .. } => parts.iter().any(|p| p.is_custom()),
            Kind::Carved { a, b, .. } | Kind::Limited { a, b } => a.is_custom() || b.is_custom(),
            Kind::Mirrored(a) => a.is_custom(),
            _ => false,
        }
    }

    pub fn away(&self, p: Vec3) -> f32 {
        (self.low - p).max(p - self.high).max(Vec3::ZERO).length()
    }

    pub fn eval(&self, points: &[Vec3]) -> PyResult<Vec<Value>> {
        let mut result = vec![(0.0, 0.0); points.len()];
        if self.is_custom() {
            self.group(points, &mut result)?;
        } else {
            for (p, r) in points.chunks(GROUP).zip(result.chunks_mut(GROUP)) {
                self.group(p, r)?;
            }
        }
        Ok(result)
    }

    fn group(&self, points: &[Vec3], out: &mut [Value]) -> PyResult<()> {
        let each = |out: &mut [Value], f: &dyn Fn(Vec3) -> Value| {
            for (o, &p) in out.iter_mut().zip(points) {
                *o = f(p);
            }
        };
        match &self.kind {
            Kind::Ball { center, radii, turn } => each(out, &|p| {
                let q = *turn * (p - *center);
                let (a, b) = ((q / *radii).length(), (q / (*radii * *radii)).length());
                (if a < 1e-3 { -radii.min_element() } else { a * (a - 1.0) / b.max(1e-6) }, 0.0)
            }),
            Kind::Block { center, half, edge, turn } => {
                each(out, &|p| (rounded((*turn * (p - *center)).abs() - *half + *edge, *edge), 0.0))
            }
            Kind::Disc { center, turn, radius, half, edge } => each(out, &|p| {
                let q = *turn * (p - *center);
                let (a, b) = (q.y.hypot(q.z) - radius + edge, q.x.abs() - half + edge);
                (a.max(0.0).hypot(b.max(0.0)) + a.max(b).min(0.0) - edge, 0.0)
            }),
            Kind::Ring { center, turn, radius, thick, stretch } => each(out, &|p| {
                let q = *turn * (p - *center);
                ((q.y.hypot((q.z.abs() - stretch).max(0.0)) - radius).hypot(q.x) - thick, 0.0)
            }),
            Kind::Tube { curve, radius, flat, strands, depth, twist } => {
                let (low, high) = bounds(points);
                let near = curve.candidates((low + high) / 2.0, low.distance(high) / 2.0);
                let thin = flat.min(1.0);
                each(out, &|p| {
                    let l = curve.local(p, &near);
                    let r = profile(radius, l.t).max(1e-4);
                    let (a, b) = (l.x / r, l.y / (r * flat));
                    let round = (a * a + b * b + (l.past / r).powi(2)).sqrt();
                    let mut shade = 0.0;
                    if *strands > 0.0 {
                        let angle = b.atan2(a) * strands + twist * l.t * std::f32::consts::TAU;
                        // Rounded valleys, and none on the caps, where they would all meet.
                        shade = (0.5 - 0.5 * angle.cos()).powi(2)
                            * round.min(1.0)
                            * (1.0 - 2.0 * l.past.abs() / r).clamp(0.0, 1.0);
                    }
                    ((round - 1.0) * r * thin + depth * r * thin * shade, shade)
                })
            }
            Kind::Braid { strands, width, mean } => {
                let (low, high) = bounds(points);
                let (center, reach) = ((low + high) / 2.0, low.distance(high) / 2.0);
                let near: Vec<_> = strands.iter().map(|s| s.candidates(center, reach)).collect();
                each(out, &|p| {
                    let (mut first, mut second, mut own) = (f32::MAX, f32::MAX, 0.0);
                    for (strand, near) in strands.iter().zip(&near) {
                        let l = strand.local(p, near);
                        let r = profile(width, l.t) * 0.255;
                        let fine = (0.5 - 0.5 * (l.y.atan2(l.x) * 5.0).cos()).powi(2)
                            * (1.0 - 2.0 * l.past.abs() / r).clamp(0.0, 1.0);
                        let d = (l.x * l.x + l.y * l.y + l.past * l.past).sqrt() - r * (1.0 - 0.08 * fine);
                        if d < first {
                            (second, first, own) = (first, d, fine);
                        } else {
                            second = second.min(d);
                        }
                    }
                    let gap = (1.0 - (second - first) / (mean * 0.13)).clamp(0.0, 1.0);
                    (first, gap.max(0.35 * own))
                })
            }
            Kind::Join { parts, blend } => {
                out.fill((9.0, 0.0));
                let (low, high) = bounds(points);
                let mut some = vec![(0.0, 0.0); points.len()];
                for part in parts {
                    if (low - 0.06).cmpgt(part.high).any() || (high + 0.06).cmplt(part.low).any() {
                        // Far away, the box is a safe estimate.
                        for (o, &p) in out.iter_mut().zip(points) {
                            o.0 = o.0.min(part.away(p));
                        }
                        continue;
                    }
                    part.group(points, &mut some)?;
                    for (o, &(e, s)) in out.iter_mut().zip(&some) {
                        if *blend > 0.0 {
                            let h = (0.5 + 0.5 * (o.0 - e) / blend).clamp(0.0, 1.0);
                            *o = (o.0 + h * (e - o.0) - blend * h * (1.0 - h), o.1 + h * (s - o.1));
                        } else if e < o.0 {
                            *o = (e, s);
                        }
                    }
                }
            }
            Kind::Carved { a, b, blend } => {
                let mut other = vec![(0.0, 0.0); points.len()];
                a.group(points, out)?;
                b.group(points, &mut other)?;
                for (o, &(b, _)) in out.iter_mut().zip(&other) {
                    let b = -b;
                    if *blend > 0.0 {
                        let h = (0.5 + 0.5 * (b - o.0) / blend).clamp(0.0, 1.0);
                        o.0 += h * (b - o.0) + blend * h * (1.0 - h);
                    } else {
                        o.0 = o.0.max(b);
                    }
                }
            }
            Kind::Limited { a, b } => {
                let mut other = vec![(0.0, 0.0); points.len()];
                a.group(points, out)?;
                b.group(points, &mut other)?;
                for (o, &(b, _)) in out.iter_mut().zip(&other) {
                    o.0 = o.0.max(b);
                }
            }
            Kind::Mirrored(a) => {
                let flipped: Vec<Vec3> = points.iter().map(|p| Vec3::new(-p.x, p.y, p.z)).collect();
                a.group(&flipped, out)?;
            }
            Kind::Custom(field) => {
                let values = Python::attach(|py| crate::api::call_field(py, field, points))?;
                out.copy_from_slice(&values);
            }
        }
        Ok(())
    }
}
