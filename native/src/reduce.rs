//! Fewer triangles for the same shape, by joining the two ends of edges where that costs least.
//!
//! The work is cut in boxes that run at the same time. Points shared by two boxes stay, and the next round
//! cuts elsewhere, as Nanite does with its clusters. Each round allows a larger error, so the order is nearly
//! that of one long run over the whole mesh. The end, with few triangles left, is such a run.

use glam::{DMat3, DVec3, Vec3};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// The squared distance to a set of planes, weighted by area.
#[derive(Clone, Copy, Default)]
struct Quadric {
    /// xx, yy, zz, xy, xz, yz
    a: [f64; 6],
    b: DVec3,
    c: f64,
    area: f64,
}

/// Pulls points a little toward where they were. Else they slide along flat parts and make slivers.
const STAY: f64 = 3e-4;

impl Quadric {
    fn face(p: DVec3, n: DVec3, area: f64, weight: f64, spot: DVec3) -> Self {
        let (d, w, s) = (-n.dot(p), area * weight, area * weight * STAY);
        Quadric {
            a: [n.x * n.x * w + s, n.y * n.y * w + s, n.z * n.z * w + s, n.x * n.y * w, n.x * n.z * w, n.y * n.z * w],
            b: n * d * w - spot * s,
            c: d * d * w + spot.length_squared() * s,
            area,
        }
    }

    fn plus(mut self, o: &Self) -> Self {
        for (a, b) in self.a.iter_mut().zip(o.a) {
            *a += b;
        }
        self.b += o.b;
        self.c += o.c;
        self.area += o.area;
        self
    }

    fn at(&self, p: DVec3) -> f64 {
        let [xx, yy, zz, xy, xz, yz] = self.a;
        let square = xx * p.x * p.x + yy * p.y * p.y + zz * p.z * p.z;
        let mixed = xy * p.x * p.y + xz * p.x * p.z + yz * p.y * p.z;
        (square + 2.0 * (mixed + self.b.dot(p)) + self.c).max(0.0)
    }

    fn best(&self, a: DVec3, b: DVec3) -> DVec3 {
        let middle = (a + b) / 2.0;
        let [xx, yy, zz, xy, xz, yz] = self.a;
        let pull = 1e-3 * (xx + yy + zz) + 1e-300;
        let m = DMat3::from_cols(
            DVec3::new(xx + pull, xy, xz),
            DVec3::new(xy, yy + pull, yz),
            DVec3::new(xz, yz, zz + pull),
        );
        let p = m.inverse() * (middle * pull - self.b);
        if p.is_finite() && p.distance_squared(middle) <= a.distance_squared(b) {
            return p;
        }
        [middle, a, b].into_iter().min_by(|p, q| self.at(*p).total_cmp(&self.at(*q))).unwrap()
    }
}

struct Join {
    cost: f64,
    ends: [u32; 2],
    age: [u32; 2],
    to: DVec3,
}

impl PartialEq for Join {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Join {}
impl PartialOrd for Join {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Join {
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost).then_with(|| o.ends.cmp(&self.ends))
    }
}

/// A part of the mesh with its own numbers.
struct Part {
    points: Vec<DVec3>,
    quadrics: Vec<Quadric>,
    fixed: Vec<bool>,
    faces: Vec<[u32; 3]>,
    /// The faces around each point. Those that are gone may still be listed.
    around: Vec<Vec<u32>>,
    age: Vec<u32>,
    alive: usize,
    /// No edge gets longer than this, squared.
    longest: f64,
    /// Let thin parts close up and vanish. Else the surface keeps its holes and pieces.
    loose: bool,
}

const GONE: [u32; 3] = [u32::MAX; 3];

impl Part {
    fn new(
        points: Vec<DVec3>,
        quadrics: Vec<Quadric>,
        fixed: Vec<bool>,
        faces: Vec<[u32; 3]>,
        longest: f64,
        loose: bool,
    ) -> Self {
        let mut around = vec![vec![]; points.len()];
        for (i, f) in faces.iter().enumerate() {
            for &v in f {
                around[v as usize].push(i as u32);
            }
        }
        let (age, alive) = (vec![0; points.len()], faces.len());
        Part { points, quadrics, fixed, faces, around, age, alive, longest, loose }
    }

    fn join(&self, a: u32, b: u32) -> Option<Join> {
        let (i, j) = (a as usize, b as usize);
        if self.fixed[i] || self.fixed[j] {
            return None;
        }
        let q = self.quadrics[i].plus(&self.quadrics[j]);
        let to = q.best(self.points[i], self.points[j]);
        // The mean over the area, not the sum: small parts count as much as large ones.
        let cost = q.at(to) / q.area.max(1e-300);
        Some(Join { cost, ends: [a, b], age: [self.age[i], self.age[j]], to })
    }

    fn neighbors(&self, v: u32, list: &mut Vec<u32>) {
        list.clear();
        for &f in &self.around[v as usize] {
            list.extend(self.faces[f as usize].iter().filter(|&&o| o != v && o != u32::MAX));
        }
        list.sort_unstable();
    }

    /// Whether the surface stays a surface, and no triangle turns over or gets too thin.
    fn allowed(&self, join: &Join, lists: &mut [Vec<u32>; 2]) -> bool {
        let [a, b] = join.ends;
        for (k, v) in [a, b].into_iter().enumerate() {
            self.neighbors(v, &mut lists[k]);
            if self.loose {
                lists[k].dedup();
                continue;
            }
            // Every neighbor is in two faces, else this is a border or several sheets meet here.
            if lists[k].len() % 2 == 1 || lists[k].chunks(2).any(|p| p[0] != p[1]) {
                return false;
            }
            lists[k].dedup();
            if lists[k].len() * 2 < 6 || lists[k].windows(2).any(|p| p[0] == p[1]) {
                return false;
            }
        }
        let shared = lists[0].iter().filter(|v| lists[1].binary_search(v).is_ok()).count();
        if (shared != 2 && !self.loose) || lists[0].len() + lists[1].len() > 28 {
            return false;
        }
        for (v, other) in [(a, b), (b, a)] {
            for &f in &self.around[v as usize] {
                let f = self.faces[f as usize];
                if f == GONE || f.contains(&other) {
                    continue;
                }
                let k = f.iter().position(|&o| o == v).unwrap();
                let (p, q) = (self.points[f[(k + 1) % 3] as usize], self.points[f[(k + 2) % 3] as usize]);
                let old = (p - self.points[v as usize]).cross(q - self.points[v as usize]);
                if self.loose && self.folds(f, k, other) {
                    continue;
                }
                let (s, t) = (p - join.to, q - join.to);
                let new = s.cross(t);
                let long = s.length_squared().max(t.length_squared());
                if long > self.longest {
                    return false;
                }
                let sides = old.length() * new.length();
                if old.dot(new) <= 0.2 * sides || new.length() < 0.03 * long.max(p.distance_squared(q)) {
                    // A thin triangle may still become a better one.
                    let was = old.length() / old_long(self.points[v as usize], p, q);
                    if old.dot(new) <= 0.2 * sides || new.length() / long.max(p.distance_squared(q)) < was {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Whether the face falls onto one around `other` that looks the other way. Then both go.
    fn folds(&self, f: [u32; 3], k: usize, other: u32) -> bool {
        let (p, q) = (f[(k + 1) % 3], f[(k + 2) % 3]);
        self.around[other as usize].iter().any(|&g| {
            let g = self.faces[g as usize];
            (0..3).any(|k| g[k] == other && g[(k + 1) % 3] == q && g[(k + 2) % 3] == p)
        })
    }

    /// Remove pairs of faces with the same points that look opposite ways: a part that has no thickness left.
    fn unfold(&mut self, a: u32) {
        let list = self.around[a as usize].clone();
        for (i, &f) in list.iter().enumerate() {
            let one = self.faces[f as usize];
            if one == GONE {
                continue;
            }
            let k = one.iter().position(|&v| v == a).unwrap();
            let back = [a, one[(k + 2) % 3], one[(k + 1) % 3]];
            let twin = list[i + 1..].iter().find(|&&g| {
                let g = self.faces[g as usize];
                g == back || g == [back[1], back[2], back[0]] || g == [back[2], back[0], back[1]]
            });
            if let Some(&g) = twin {
                self.faces[f as usize] = GONE;
                self.faces[g as usize] = GONE;
                self.alive -= 2;
            }
        }
    }

    fn apply(&mut self, join: &Join) {
        let [a, b] = join.ends.map(|v| v as usize);
        let moved = std::mem::take(&mut self.around[b]);
        for &i in &moved {
            let f = &mut self.faces[i as usize];
            if *f == GONE {
                continue;
            }
            if f.contains(&join.ends[0]) {
                *f = GONE;
                self.alive -= 1;
            } else {
                *f = f.map(|v| if v == join.ends[1] { join.ends[0] } else { v });
            }
        }
        self.around[a].extend(moved);
        if self.loose {
            self.unfold(join.ends[0]);
        }
        let faces = &self.faces;
        self.around[a].retain(|&f| faces[f as usize] != GONE);
        self.points[a] = join.to;
        self.quadrics[a] = self.quadrics[a].plus(&self.quadrics[b]);
        self.age[a] += 1;
        self.age[b] += 1;
    }

    /// Join edges until one costs more than `limit` or `goal` faces are left. Returns the highest cost.
    fn run(&mut self, limit: f64, goal: usize) -> f64 {
        let mut heap = BinaryHeap::new();
        for f in &self.faces {
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                if a < b && b != u32::MAX {
                    heap.extend(self.join(a, b).filter(|j| j.cost <= limit));
                }
            }
        }
        let (mut worst, mut lists, mut near) = (0.0f64, [vec![], vec![]], vec![]);
        while self.alive > goal {
            let Some(join) = heap.pop() else { break };
            let [a, b] = join.ends;
            if join.age != [self.age[a as usize], self.age[b as usize]] || !self.allowed(&join, &mut lists) {
                continue;
            }
            self.apply(&join);
            worst = worst.max(join.cost);
            self.neighbors(a, &mut near);
            near.dedup();
            heap.extend(near.iter().filter_map(|&v| self.join(a.min(v), a.max(v))).filter(|j| j.cost <= limit));
        }
        worst
    }
}

fn old_long(v: DVec3, p: DVec3, q: DVec3) -> f64 {
    p.distance_squared(q).max(p.distance_squared(v)).max(q.distance_squared(v)).max(1e-300)
}

pub struct Reduced {
    pub points: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub error: f32,
}

pub struct Reducer {
    points: Vec<DVec3>,
    quadrics: Vec<Quadric>,
    faces: Vec<[u32; 3]>,
    error: f64,
}

impl Reducer {
    /// `weight` says how much more each point matters. At 2, half the error is allowed.
    pub fn new(points: &[Vec3], faces: Vec<[u32; 3]>, weight: &[f32]) -> Self {
        let points: Vec<DVec3> = points.iter().map(|p| p.as_dvec3()).collect();
        let mut quadrics = vec![Quadric::default(); points.len()];
        let each: Vec<(DVec3, f64)> = faces
            .par_iter()
            .map(|f| {
                let [a, b, c] = f.map(|v| points[v as usize]);
                let n = (b - a).cross(c - a);
                (n.normalize_or_zero(), n.length() / 6.0)
            })
            .collect();
        for (f, (n, area)) in faces.iter().zip(each) {
            let at = points[f[0] as usize];
            for v in f.map(|v| v as usize) {
                let w = (weight[v] as f64).powi(2);
                quadrics[v] = quadrics[v].plus(&Quadric::face(at, n, area, w, points[v]));
            }
        }
        Reducer { points, quadrics, faces, error: 0.0 }
    }

    /// One round in boxes of `size`, cut at `shift`.
    fn round(&mut self, size: f64, shift: f64, limit: f64, longest: f64, loose: bool) {
        let mut keyed: Vec<(u32, [u32; 3])> = self
            .faces
            .par_iter()
            .map(|&f| {
                let p = f.map(|v| self.points[v as usize]);
                let c = ((p[0] + p[1] + p[2]) / 3.0 + 1.5) / size + shift;
                ((c.x as u32) << 20 | (c.y as u32) << 10 | c.z as u32, f)
            })
            .collect();
        keyed.par_sort_by_key(|k| k.0);
        let (mut owner, mut fixed) = (vec![u32::MAX; self.points.len()], vec![false; self.points.len()]);
        for (key, f) in &keyed {
            for v in f.map(|v| v as usize) {
                if owner[v] == u32::MAX {
                    owner[v] = *key;
                } else if owner[v] != *key {
                    fixed[v] = true;
                }
            }
        }
        let done: Vec<(Vec<u32>, Part, f64)> = keyed
            .par_chunk_by(|a, b| a.0 == b.0)
            .map(|group| {
                let mut ids: Vec<u32> = group.iter().flat_map(|g| g.1).collect();
                ids.sort_unstable();
                ids.dedup();
                let faces = group.iter().map(|g| g.1.map(|v| ids.binary_search(&v).unwrap() as u32)).collect();
                let pick = |v: &u32| *v as usize;
                let mut part = Part::new(
                    ids.iter().map(|v| self.points[pick(v)]).collect(),
                    ids.iter().map(|v| self.quadrics[pick(v)]).collect(),
                    ids.iter().map(|v| fixed[pick(v)]).collect(),
                    faces,
                    longest,
                    loose,
                );
                let worst = part.run(limit, 0);
                (ids, part, worst)
            })
            .collect();
        self.faces.clear();
        for (ids, part, worst) in done {
            self.error = self.error.max(worst);
            for (i, &v) in ids.iter().enumerate().filter(|(i, _)| !part.fixed[*i]) {
                self.points[v as usize] = part.points[i];
                self.quadrics[v as usize] = part.quadrics[i];
            }
            self.faces.extend(part.faces.iter().filter(|f| **f != GONE).map(|f| f.map(|v| ids[v as usize])));
        }
        self.pack();
    }

    fn pack(&mut self) {
        let mut number = vec![u32::MAX; self.points.len()];
        let mut kept = vec![];
        for f in &mut self.faces {
            for v in f {
                let old = *v as usize;
                if number[old] == u32::MAX {
                    number[old] = kept.len() as u32;
                    kept.push(old);
                }
                *v = number[old];
            }
        }
        self.points = kept.iter().map(|&v| self.points[v]).collect();
        self.quadrics = kept.iter().map(|&v| self.quadrics[v]).collect();
    }

    /// Reduce to at most `goal` faces if the shape allows it. Call it again for fewer.
    pub fn reduce(&mut self, goal: usize, longest: f64, loose: bool) -> Reduced {
        let (longest, mut limit) = (longest * longest, (2e-5f64).powi(2));
        for k in 0.. {
            if self.faces.len() <= (4 * goal).max(200_000) || limit > 1e-4 {
                break;
            }
            self.round(0.11, [0.0, 0.5, 0.25, 0.75][k % 4], limit, longest, loose);
            limit *= 2.5;
        }
        while self.faces.len() > goal {
            let count = self.points.len();
            let mut part = Part::new(
                std::mem::take(&mut self.points),
                std::mem::take(&mut self.quadrics),
                vec![false; count],
                std::mem::take(&mut self.faces),
                longest,
                loose,
            );
            let before = part.alive;
            self.error = self.error.max(part.run(f64::MAX, goal));
            let after = part.alive;
            (self.points, self.quadrics) = (part.points, part.quadrics);
            self.faces = part.faces.into_iter().filter(|f| *f != GONE).collect();
            self.pack();
            // What was refused may be fine after its surroundings changed.
            if before - after < before / 200 + 1 {
                break;
            }
        }
        Reduced {
            points: self.points.iter().map(|p| p.as_vec3().to_array()).collect(),
            faces: self.faces.clone(),
            error: self.error.sqrt() as f32,
        }
    }
}
