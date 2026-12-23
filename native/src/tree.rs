//! The sparse voxel octree.
//!
//! The space is cut in 64^3 boxes. A box near the surface holds a brick of 8^3 cells, or eight smaller
//! boxes, and so on. Everything else is one number, inside or outside. A brick has 9^3 samples: the ones
//! on its border are repeated in its neighbors.

use crate::paint::Paint;
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use std::sync::Arc;

pub const BOUND: f32 = 1.01;
pub const TOP: i32 = 64;
pub const LEVELS: i32 = 4;
pub const FINE: i32 = (TOP * 8) << (LEVELS - 1);
pub const UNIT: f32 = 2.0 * BOUND / FINE as f32;
/// Distances are cut off here.
pub const FAR: f32 = 0.04;
pub const OUTSIDE: i32 = -1;
pub const INSIDE: i32 = -2;
/// SPLIT minus the place of the first of eight children.
pub const SPLIT: i32 = -3;
pub const SIDE: usize = 9;
pub const COUNT: usize = 729;
pub const STEP: f32 = FAR / 32760.0;

pub fn pack(d: f32) -> i16 {
    (d.clamp(-FAR, FAR) / STEP).round() as i16
}

pub fn unpack(d: i16) -> f32 {
    d as f32 * STEP
}

pub fn scale(level: i32) -> i32 {
    1 << (LEVELS - 1 - level)
}

pub fn cell_size(level: i32) -> f32 {
    UNIT * scale(level) as f32
}

pub fn index(x: usize, y: usize, z: usize) -> usize {
    (x * SIDE + y) * SIDE + z
}

pub fn corner(i: usize) -> IVec3 {
    IVec3::new((i / 81) as i32, (i / 9 % 9) as i32, (i % 9) as i32)
}

pub fn octant(o: usize) -> IVec3 {
    IVec3::new((o & 1) as i32, (o >> 1 & 1) as i32, (o >> 2 & 1) as i32)
}

pub fn place(q: Vec3) -> Vec3 {
    q * UNIT - BOUND
}

/// One value for the whole brick, or one per sample.
#[derive(Clone)]
pub enum Layer<T> {
    One(T),
    All(Box<[T; COUNT]>),
}

impl<T: Copy + PartialEq> Layer<T> {
    pub fn get(&self, i: usize) -> T {
        match self {
            Layer::One(v) => *v,
            Layer::All(a) => a[i],
        }
    }

    pub fn change(&mut self, f: impl Fn(usize, T) -> T) {
        let new: [T; COUNT] = std::array::from_fn(|i| f(i, self.get(i)));
        *self = Self::from(new);
    }

    pub fn from(values: [T; COUNT]) -> Self {
        if values.iter().all(|v| *v == values[0]) {
            Layer::One(values[0])
        } else {
            Layer::All(Box::new(values))
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Layer::One(_) => 0,
            Layer::All(_) => std::mem::size_of::<[T; COUNT]>(),
        }
    }
}

#[derive(Clone)]
pub struct Brick {
    pub at: IVec3,
    pub level: i32,
    pub dist: [i16; COUNT],
    pub relief: Layer<i16>,
    pub rgb: Layer<[u8; 3]>,
    /// How much of the color was painted here, and does not come from the original paint.
    pub edit: Layer<u8>,
    pub metal: Layer<u8>,
    pub rough: Layer<u8>,
}

impl Brick {
    pub fn new(at: IVec3, level: i32, d: f32) -> Self {
        Brick {
            at,
            level,
            dist: [pack(d); COUNT],
            relief: Layer::One(0),
            rgb: Layer::One([0; 3]),
            edit: Layer::One(0),
            metal: Layer::One(0),
            rough: Layer::One(204),
        }
    }

    pub fn first(&self) -> IVec3 {
        self.at * 8 * scale(self.level)
    }

    pub fn point(&self, i: usize) -> Vec3 {
        place((self.first() + corner(i) * scale(self.level)).as_vec3())
    }

    pub fn low(&self) -> Vec3 {
        place(self.first().as_vec3())
    }

    pub fn width(&self) -> f32 {
        8.0 * cell_size(self.level)
    }

    /// The smallest distance to the surface.
    pub fn nearest(&self) -> f32 {
        unpack(self.dist.iter().map(|d| d.saturating_abs()).min().unwrap())
    }

    pub fn field(&self, i: usize, relief: bool) -> f32 {
        unpack(self.dist[i]) - if relief { unpack(self.relief.get(i)) } else { 0.0 }
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Brick>()
            + self.relief.bytes()
            + self.rgb.bytes()
            + self.edit.bytes()
            + self.metal.bytes()
            + self.rough.bytes()
    }
}

/// Where a point is in a brick: its cell and the share of the way through it.
pub struct Spot<'a> {
    pub brick: &'a Brick,
    low: [usize; 3],
    part: Vec3,
}

impl Spot<'_> {
    pub fn mix(&self, value: impl Fn(usize) -> f32) -> f32 {
        let [x, y, z] = self.low;
        let i = index(x, y, z);
        let f = self.part;
        let along = |i: usize| value(i) + (value(i + 1) - value(i)) * f.z;
        let flat = |i: usize| {
            let a = along(i);
            a + (along(i + 9) - a) * f.y
        };
        let a = flat(i);
        a + (flat(i + 81) - a) * f.x
    }

    pub fn field(&self, relief: bool) -> f32 {
        if relief && !matches!(self.brick.relief, Layer::One(0)) {
            self.mix(|i| self.brick.field(i, true))
        } else {
            self.mix(|i| self.brick.dist[i] as f32) * STEP
        }
    }

    pub fn rgb(&self) -> Vec3 {
        if let Layer::One(c) = self.brick.rgb {
            return Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32) / 255.0;
        }
        Vec3::from_array(std::array::from_fn(|k| self.mix(|i| self.brick.rgb.get(i)[k] as f32))) / 255.0
    }

    pub fn share(&self, layer: &Layer<u8>) -> f32 {
        match layer {
            Layer::One(v) => *v as f32 / 255.0,
            _ => self.mix(|i| layer.get(i) as f32) / 255.0,
        }
    }
}

#[derive(Clone)]
pub struct Tree {
    /// First the 64^3 boxes, then groups of eight children.
    pub nodes: Vec<i32>,
    pub bricks: Vec<Option<Box<Brick>>>,
    pub free: Vec<u32>,
    /// The colors where nothing was painted here.
    pub paint: Option<Arc<Paint>>,
}

impl Default for Tree {
    fn default() -> Self {
        Tree { nodes: vec![OUTSIDE; (TOP * TOP * TOP) as usize], bricks: vec![], free: vec![], paint: None }
    }
}

pub struct Found {
    pub value: i32,
    pub level: i32,
}

impl Tree {
    pub fn top(at: IVec3) -> usize {
        ((at.x * TOP + at.y) * TOP + at.z) as usize
    }

    /// The box around a smallest cell.
    pub fn locate(&self, q: IVec3) -> Found {
        let q = q.clamp(IVec3::ZERO, IVec3::splat(FINE - 1));
        let mut node = Self::top(q >> (LEVELS + 2));
        let (mut value, mut level) = (self.nodes[node], 0);
        while value <= SPLIT {
            let bit = (q >> (LEVELS + 1 - level)) & 1;
            node = (SPLIT - value) as usize + (bit.x + 2 * bit.y + 4 * bit.z) as usize;
            value = self.nodes[node];
            level += 1;
        }
        Found { value, level }
    }

    pub fn brick(&self, slot: i32) -> &Brick {
        self.bricks[slot as usize].as_ref().unwrap()
    }

    pub fn slots(&self) -> Vec<u32> {
        (0..self.bricks.len() as u32).filter(|&s| self.bricks[s as usize].is_some()).collect()
    }

    pub fn spot(&self, p: Vec3) -> Result<Spot<'_>, i32> {
        self.spot_at((p + BOUND) / UNIT)
    }

    /// `q` is in smallest cells. Gives INSIDE or OUTSIDE where there is no brick.
    pub fn spot_at(&self, q: Vec3) -> Result<Spot<'_>, i32> {
        let q = q.clamp(Vec3::ZERO, Vec3::splat(FINE as f32 - 1e-3));
        let found = self.locate(q.as_ivec3());
        if found.value < 0 {
            return Err(found.value);
        }
        Ok(Self::spot_in(self.brick(found.value), q))
    }

    fn spot_in(brick: &Brick, q: Vec3) -> Spot<'_> {
        let local = (q - brick.first().as_vec3()) / scale(brick.level) as f32;
        let low = local.floor().clamp(Vec3::ZERO, Vec3::splat(7.0));
        Spot {
            brick,
            low: [low.x as usize, low.y as usize, low.z as usize],
            part: (local - low).clamp(Vec3::ZERO, Vec3::ONE),
        }
    }

    pub fn field(&self, p: Vec3, relief: bool) -> f32 {
        match self.spot(p) {
            Ok(spot) => spot.field(relief),
            Err(INSIDE) => -FAR,
            Err(_) => FAR,
        }
    }

    /// The direction away from the surface, not of unit length.
    pub fn slope(&self, p: Vec3, relief: bool) -> Vec3 {
        let level = self.locate(((p + BOUND) / UNIT).as_ivec3()).level.min(LEVELS - 1);
        let e = cell_size(level) * 0.75;
        Vec3::from_array(std::array::from_fn(|k| {
            let step = Vec3::AXES[k] * e;
            self.field(p + step, relief) - self.field(p - step, relief)
        })) / (2.0 * e)
    }

    pub fn memory(&self) -> usize {
        self.bricks.iter().flatten().map(|b| b.bytes()).sum::<usize>() + self.nodes.len() * 4 + self.bricks.len() * 8
    }

    pub fn insert(&mut self, node: usize, brick: Brick) {
        let slot = self.free.pop().unwrap_or_else(|| {
            self.bricks.push(None);
            self.bricks.len() as u32 - 1
        });
        self.bricks[slot as usize] = Some(Box::new(brick));
        self.nodes[node] = slot as i32;
    }

    pub fn remove(&mut self, node: usize, value: i32) {
        let slot = self.nodes[node] as usize;
        self.bricks[slot] = None;
        self.free.push(slot as u32);
        self.nodes[node] = value;
    }

    /// Change some bricks at the same time.
    pub fn each<R: Send>(&mut self, slots: &[u32], work: impl Fn(usize, &mut Brick) -> R + Sync) -> Vec<R> {
        let mut order = vec![u32::MAX; self.bricks.len()];
        for (i, &s) in slots.iter().enumerate() {
            order[s as usize] = i as u32;
        }
        let mut done: Vec<(u32, R)> = self
            .bricks
            .par_iter_mut()
            .zip(&order)
            .filter(|(_, &i)| i != u32::MAX)
            .map(|(b, &i)| (i, work(i as usize, b.as_mut().unwrap())))
            .collect();
        done.par_sort_unstable_by_key(|d| d.0);
        done.into_iter().map(|d| d.1).collect()
    }

    /// The bricks that touch a box.
    pub fn reached(&self, low: Vec3, high: Vec3) -> Vec<u32> {
        self.slots()
            .into_par_iter()
            .filter(|&s| {
                let b = self.brick(s as i32);
                b.low().cmplt(high).all() && (b.low() + b.width()).cmpgt(low).all()
            })
            .collect()
    }

    /// The distances of a brick with one more sample on every side: 11^3.
    pub fn halo(&self, brick: &Brick) -> [f32; 1331] {
        let (first, unit) = (brick.first(), scale(brick.level));
        let mut result = [0.0; 1331];
        // The neighbor on each side. Most are of the same size, and quick to read.
        let mut around: [Option<Option<&Brick>>; 27] = [None; 27];
        let mut i = 0;
        for x in -1..10i32 {
            for y in -1..10i32 {
                for z in -1..10i32 {
                    let g = IVec3::new(x, y, z);
                    let own = g.clamp(IVec3::ZERO, IVec3::splat(8));
                    result[i] = if own == g {
                        unpack(brick.dist[index(x as usize, y as usize, z as usize)])
                    } else {
                        let side = g.div_euclid(IVec3::splat(8)).clamp(IVec3::NEG_ONE, IVec3::ONE);
                        let k = ((side.x + 1) * 9 + (side.y + 1) * 3 + side.z + 1) as usize;
                        let same = *around[k].get_or_insert_with(|| {
                            let q = first + side * 8 * unit;
                            if q.cmplt(IVec3::ZERO).any() || q.cmpge(IVec3::splat(FINE)).any() {
                                return None;
                            }
                            let f = self.locate(q);
                            (f.value >= 0 && f.level == brick.level).then(|| self.brick(f.value))
                        });
                        match same {
                            Some(b) => {
                                let l = g - side * 8;
                                unpack(b.dist[index(l.x as usize, l.y as usize, l.z as usize)])
                            }
                            None => match self.spot_at((first + g * unit).as_vec3()) {
                                Ok(spot) => spot.field(false),
                                // Beyond the stored band, repeat the last value instead of jumping.
                                Err(_) => unpack(brick.dist[index(own.x as usize, own.y as usize, own.z as usize)]),
                            },
                        }
                    };
                    i += 1;
                }
            }
        }
        result
    }

    /// Replace boxes of one level by eight halves. Bricks are interpolated.
    pub fn split(&mut self, boxes: &[(usize, IVec3)], level: i32) {
        let halves: Vec<Option<Vec<Result<Brick, i32>>>> = boxes
            .par_iter()
            .map(|&(node, _)| (self.nodes[node] >= 0).then(|| self.halves(self.brick(self.nodes[node]))))
            .collect();
        for (&(node, _), halves) in boxes.iter().zip(halves) {
            let first = self.nodes.len();
            let value = self.nodes[node];
            match halves {
                None => self.nodes.extend([value; 8]),
                Some(halves) => {
                    self.remove(node, OUTSIDE);
                    self.nodes.extend([OUTSIDE; 8]);
                    for (o, half) in halves.into_iter().enumerate() {
                        match half {
                            Ok(brick) => self.insert(first + o, brick),
                            Err(value) => self.nodes[first + o] = value,
                        }
                    }
                }
            }
            self.nodes[node] = SPLIT - first as i32;
        }
        debug_assert!(level < LEVELS);
    }

    fn halves(&self, brick: &Brick) -> Vec<Result<Brick, i32>> {
        // Distances use a cubic, so that no facets show.
        let halo = self.halo(brick);
        let fine = double_cubic(&halo);
        let level = brick.level + 1;
        (0..8)
            .map(|o| {
                let from = octant(o) * 8;
                let pick = |i: usize| (from + corner(i)).to_array().map(|v| v as usize);
                let dist: [f32; COUNT] = std::array::from_fn(|i| {
                    let [x, y, z] = pick(i);
                    fine[(x * 17 + y) * 17 + z]
                });
                let near = dist.iter().fold(f32::MAX, |a, d| a.min(d.abs()));
                let inside = dist.iter().filter(|d| **d < 0.0).count();
                if near >= 5.0 * cell_size(level) && (inside == 0 || inside == COUNT) {
                    // The surface does not come near: one number is enough.
                    return Err(if dist[0] < 0.0 { INSIDE } else { OUTSIDE });
                }
                let shares = |layer: &Layer<u8>| match layer {
                    Layer::One(v) => Layer::One(*v),
                    _ => Layer::from(std::array::from_fn(|i| between(pick(i), |j| layer.get(j) as f32).round() as u8)),
                };
                Ok(Brick {
                    at: brick.at * 2 + octant(o),
                    level,
                    dist: dist.map(pack),
                    relief: match &brick.relief {
                        Layer::One(v) => Layer::One(*v),
                        a => Layer::from(std::array::from_fn(|i| between(pick(i), |j| a.get(j) as f32).round() as i16)),
                    },
                    rgb: match &brick.rgb {
                        Layer::One(v) => Layer::One(*v),
                        a => Layer::from(std::array::from_fn(|i| {
                            std::array::from_fn(|k| between(pick(i), |j| a.get(j)[k] as f32).round() as u8)
                        })),
                    },
                    edit: shares(&brick.edit),
                    metal: shares(&brick.metal),
                    rough: shares(&brick.rough),
                })
            })
            .collect()
    }

    /// Forget the bricks that new solids have buried.
    pub fn prune(&mut self) {
        let old: Vec<(usize, i32)> = self
            .nodes
            .par_iter()
            .enumerate()
            .filter(|(_, &v)| v >= 0)
            .filter_map(|(node, &v)| {
                let b = self.brick(v);
                let inside = b.dist.iter().filter(|d| **d < 0).count();
                let far = b.nearest() > (3.0 * cell_size(b.level)).max(0.004);
                (far && (inside == 0 || inside == COUNT)).then_some((node, if inside > 0 { INSIDE } else { OUTSIDE }))
            })
            .collect();
        for (node, value) in old {
            self.remove(node, value);
        }
    }
}

/// A place in the doubled grid, read from the original one.
fn between(at: [usize; 3], value: impl Fn(usize) -> f32) -> f32 {
    let (low, odd) = (at.map(|v| v / 2), at.map(|v| v % 2));
    let mut total = 0.0;
    let mut count = 0.0;
    for x in 0..=odd[0] {
        for y in 0..=odd[1] {
            for z in 0..=odd[2] {
                total += value(index(low[0] + x, low[1] + y, low[2] + z));
                count += 1.0;
            }
        }
    }
    total / count
}

/// From 11^3 samples, one of them outside on each side, to 17^3 at half the distance.
fn double_cubic(halo: &[f32; 1331]) -> Vec<f32> {
    let mut a = halo.to_vec();
    let mut size = [11usize; 3];
    for axis in 0..3 {
        let mut next = size;
        next[axis] = 17;
        let mut b = vec![0.0; next[0] * next[1] * next[2]];
        let step = [size[1] * size[2], size[2], 1][axis];
        for x in 0..next[0] {
            for y in 0..next[1] {
                for z in 0..next[2] {
                    let mut at = [x, y, z];
                    let k = at[axis];
                    at[axis] = k / 2 + 1;
                    let i = (at[0] * size[1] + at[1]) * size[2] + at[2];
                    b[(x * next[1] + y) * next[2] + z] = if k % 2 == 0 {
                        a[i]
                    } else {
                        (9.0 * (a[i] + a[i + step]) - a[i - step] - a[i + 2 * step]) / 16.0
                    };
                }
            }
        }
        (a, size) = (b, next);
    }
    a
}
