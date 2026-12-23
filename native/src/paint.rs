//! The paint of a textured mesh, to look up by place.

use glam::{IVec3, Vec2, Vec3};

const GRID: i32 = 128;

pub struct Paint {
    corners: Vec<[Vec3; 3]>,
    uv: Vec<[Vec2; 3]>,
    image: Vec<u8>,
    width: usize,
    height: usize,
    low: Vec3,
    size: f32,
    /// The triangles of each cell are `ids[start[cell]..start[cell + 1]]`.
    start: Vec<u32>,
    ids: Vec<u32>,
}

/// The nearest place in a triangle, as weights of its corners.
fn nearest(p: Vec3, [a, b, c]: [Vec3; 3]) -> Vec3 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return Vec3::X;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return Vec3::Y;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-20);
        return Vec3::new(1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return Vec3::Z;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-20);
        return Vec3::new(1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-20);
        return Vec3::new(0.0, 1.0 - w, w);
    }
    let sum = (va + vb + vc).max(1e-30);
    Vec3::new(va / sum, vb / sum, vc / sum)
}

impl Paint {
    pub fn new(points: &[Vec3], uv: &[Vec2], faces: &[[u32; 3]], image: Vec<u8>, width: usize, height: usize) -> Self {
        let corners: Vec<_> = faces.iter().map(|f| f.map(|v| points[v as usize])).collect();
        let uv = faces.iter().map(|f| f.map(|v| uv[v as usize])).collect();
        let (low, high) = points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), &p| (a.min(p), b.max(p)));
        let size = ((high - low).max_element() / GRID as f32).max(1e-6) * 1.0001;
        let cells = |t: &[Vec3; 3]| {
            let at = |p: Vec3| ((p - low) / size).as_ivec3().clamp(IVec3::ZERO, IVec3::splat(GRID - 1));
            let (a, b) = (at(t[0].min(t[1]).min(t[2])), at(t[0].max(t[1]).max(t[2])));
            (a.x..=b.x).flat_map(move |x| {
                (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| ((x * GRID + y) * GRID + z) as usize))
            })
        };
        let mut start = vec![0u32; (GRID * GRID * GRID) as usize + 1];
        for t in &corners {
            cells(t).for_each(|c| start[c + 1] += 1);
        }
        for i in 1..start.len() {
            start[i] += start[i - 1];
        }
        let mut next = start.clone();
        let mut ids = vec![0; *start.last().unwrap() as usize];
        for (i, t) in corners.iter().enumerate() {
            cells(t).for_each(|c| {
                ids[next[c] as usize] = i as u32;
                next[c] += 1;
            });
        }
        Paint { corners, uv, image, width, height, low, size, start, ids }
    }

    /// The color, 0-1, at the place of the mesh that is nearest to `p`.
    pub fn color(&self, p: Vec3) -> Vec3 {
        let mut best = (f32::MAX, 0, Vec3::X);
        let mut compare = |i: usize| {
            let t = self.corners[i];
            let w = nearest(p, t);
            let d = p.distance_squared(t[0] * w.x + t[1] * w.y + t[2] * w.z);
            if d < best.0 {
                best = (d, i, w);
            }
            best.0
        };
        if self.corners.len() <= 16 {
            // A flat picture. Everything is far from it, and the grid would be slow.
            (0..self.corners.len()).for_each(|i| {
                compare(i);
            });
            return self.at(best.1, best.2);
        }
        let at = ((p - self.low) / self.size).floor().as_ivec3();
        let mut far = f32::MAX;
        for ring in 0..GRID {
            let reach = (ring - 1).max(0) as f32 * self.size;
            if far < f32::MAX && far.sqrt() <= reach {
                break;
            }
            let (a, b) = ((at - ring).max(IVec3::ZERO), (at + ring).min(IVec3::splat(GRID - 1)));
            for x in a.x..=b.x {
                for y in a.y..=b.y {
                    let shell = (x - at.x).abs() == ring || (y - at.y).abs() == ring;
                    let step = if shell || ring == 0 { 1 } else { 2 * ring };
                    let mut z = if shell { a.z } else { at.z - ring };
                    while z <= b.z {
                        if z >= 0 {
                            let c = ((x * GRID + y) * GRID + z) as usize;
                            for &i in &self.ids[self.start[c] as usize..self.start[c + 1] as usize] {
                                far = compare(i as usize);
                            }
                        }
                        z += step;
                    }
                }
            }
        }
        self.at(best.1, best.2)
    }

    fn at(&self, triangle: usize, w: Vec3) -> Vec3 {
        let t = self.uv[triangle];
        self.pixel(t[0] * w.x + t[1] * w.y + t[2] * w.z)
    }

    fn pixel(&self, uv: Vec2) -> Vec3 {
        let x = (uv.x * self.width as f32 - 0.5).clamp(0.0, self.width as f32 - 1.0);
        let y = (uv.y * self.height as f32 - 0.5).clamp(0.0, self.height as f32 - 1.0);
        let (i, j) = (x as usize, y as usize);
        let (f, g) = (x - i as f32, y - j as f32);
        let at = |i: usize, j: usize| {
            let k = 3 * (j.min(self.height - 1) * self.width + i.min(self.width - 1));
            Vec3::new(self.image[k] as f32, self.image[k + 1] as f32, self.image[k + 2] as f32)
        };
        (at(i, j).lerp(at(i + 1, j), f)).lerp(at(i, j + 1).lerp(at(i + 1, j + 1), f), g) / 255.0
    }
}
