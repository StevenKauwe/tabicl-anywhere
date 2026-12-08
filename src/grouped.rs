//! Experimental intervals for totals of named groups. These are not joint draws or a Bayesian uncertainty split.
//! The two labeled holdouts must be independent groups not used for fitting the underlying row model.

use crate::fit::Kv;
use crate::model::Model;
use crate::predict::{IclWeights, PredictOpts, Stats};
use crate::store::{Bundle, MemStore};
use crate::table::{fit_regressor_on, ClassifierOpts, Regression, Regressor};
use std::collections::{BTreeMap, BTreeSet};
use std::io;

const Z95: f64 = 1.644_853_626_951_472_2;
pub const MAX_ROWS: usize = 2048;
pub const MAX_FEATURES: usize = 64;
const MAX_GROUP_ROWS: usize = 128;
const MIN_DEPENDENCE_GROUPS: usize = 20;
const MIN_CALIBRATION_GROUPS: usize = 30;
const MIN_GROUPS_OF_QUERY_SIZE: usize = 3;

#[derive(Clone, Copy)]
pub struct Rows<'a> {
    /// Numeric features in row-major order, with no group identifier column.
    pub features: &'a [f64],
    pub groups: &'a [&'a str],
}

#[derive(Clone, Copy)]
pub struct Observed<'a> {
    pub rows: Rows<'a>,
    pub targets: &'a [f64],
}

pub struct Request<'a> {
    pub features_per_row: usize,
    pub train: Observed<'a>,
    pub dependence: Observed<'a>,
    pub calibration: Observed<'a>,
    pub query: Rows<'a>,
}

#[derive(Debug)]
pub struct GroupTotal {
    pub group: String,
    pub rows: usize,
    pub prediction: f64,
    pub low90: f64,
    pub high90: f64,
}

#[derive(Debug)]
pub struct GroupTotals {
    /// Shrunk positive dependence estimate. Zero means the holdout did not show enough positive dependence.
    pub rho: f64,
    pub calibration_groups: usize,
    pub groups: Vec<GroupTotal>,
}

type Groups<'a> = BTreeMap<&'a str, Vec<usize>>;

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn index<'a>(name: &str, rows: Rows<'a>, h: usize) -> io::Result<Groups<'a>> {
    let n = rows.groups.len();
    if n == 0 || n > MAX_ROWS || rows.features.len() != n * h || rows.features.iter().any(|x| x.is_infinite()) {
        return Err(bad(format!("{name}: expected 1 to {MAX_ROWS} rows with {h} features each (no infinities)")));
    }
    let mut groups = Groups::new();
    for (i, key) in rows.groups.iter().enumerate() {
        let key = key.trim();
        if key.is_empty() || key.len() > 128 {
            return Err(bad(format!("{name}: group IDs must be 1 to 128 bytes")));
        }
        let members = groups.entry(key).or_default();
        members.push(i);
        if members.len() > MAX_GROUP_ROWS {
            return Err(bad(format!("{name}: at most {MAX_GROUP_ROWS} rows per group")));
        }
    }
    Ok(groups)
}

fn row_scales(r: &Regression) -> io::Result<Vec<f64>> {
    let s: Vec<_> = r.quantiles.chunks_exact(2).map(|q| (q[1] - q[0]) / (2.0 * Z95)).collect();
    if r.mean.iter().any(|v| !v.is_finite()) || s.len() != r.mean.len() || s.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(bad("non-finite predictions or zero row interval spread; cannot calibrate group totals"));
    }
    Ok(s)
}

fn dependence(r: &Regression, y: &[f64], s: &[f64], g: &Groups<'_>) -> f64 {
    // Standardized, clipped residuals from genuine held-out groups only.
    let mut z: Vec<_> = y.iter().zip(&r.mean).zip(s).map(|((&actual, &mu), &sd)| ((actual - mu) / sd).clamp(-4.0, 4.0)).collect();
    let mean = z.iter().sum::<f64>() / z.len() as f64;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / z.len() as f64).sqrt();
    if sd == 0.0 {
        return 0.0;
    }
    z.iter_mut().for_each(|v| *v = (*v - mean) / sd);
    // Treat each group as one observation, so a large group does not dominate the estimate.
    let pairs: Vec<_> = g
        .values()
        .filter(|rows| rows.len() > 1)
        .map(|rows| {
            let total = rows.iter().map(|&i| z[i]).sum::<f64>();
            let sq = rows.iter().map(|&i| z[i].powi(2)).sum::<f64>();
            (total.powi(2) - sq) / (rows.len() * (rows.len() - 1)) as f64
        })
        .collect();
    let m = pairs.len() as f64;
    let mean = pairs.iter().sum::<f64>() / m;
    let se = (pairs.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m * (m - 1.0))).sqrt();
    // Heuristic signal gate, not a significance guarantee or an inference about causality.
    if mean > Z95 * se {
        (mean * m / (m + 8.0)).clamp(0.0, 0.95)
    } else {
        0.0
    }
}

fn total(mean: &[f64], scale: &[f64], ix: &[usize], rho: f64) -> (f64, f64) {
    let center = ix.iter().map(|&i| mean[i]).sum::<f64>();
    let sum_s = ix.iter().map(|&i| scale[i]).sum::<f64>();
    let sum_s2 = ix.iter().map(|&i| scale[i].powi(2)).sum::<f64>();
    // A diagonal plus one shared factor is PSD by construction; no dense covariance is built.
    (center, ((1.0 - rho) * sum_s2 + rho * sum_s.powi(2)).sqrt())
}

fn multiplier(scores: &mut [f64]) -> io::Result<f64> {
    // 1-indexed split-conformal order statistic ceil((n + 1) * 0.9).
    let rank = (9 * (scores.len() + 1)).div_ceil(10);
    if rank > scores.len() {
        return Err(bad("too few independent calibration groups for a finite 90% interval"));
    }
    Ok(*scores.select_nth_unstable_by(rank - 1, f64::total_cmp).1)
}

/// Fit the unchanged row regressor (one i16 member), estimate positive dependence on the first holdout,
/// and calibrate the whole-group interval on a *different* holdout. No fit bundle or labels are persisted.
/// Group identities must be disjoint throughout; callers must use the same IDs for the same real groups
/// and independently observed groups with an exchangeable distribution of sizes and errors.
/// This is not a guarantee for an individual group, changed conditions, or nonexchangeable data.
pub fn fit_predict_group_totals(model: &Model, req: Request<'_>) -> io::Result<GroupTotals> {
    let h = req.features_per_row;
    if h == 0 || h > MAX_FEATURES {
        return Err(bad(format!("expected 1 to {MAX_FEATURES} features")));
    }
    for (name, observed) in [("train", req.train), ("dependence", req.dependence), ("calibration", req.calibration)] {
        if observed.targets.len() != observed.rows.groups.len() || observed.targets.iter().any(|v| !(*v as f32).is_finite()) {
            return Err(bad(format!("{name}: an observed finite target in float32 range is required for each row")));
        }
    }
    let train = index("train", req.train.rows, h)?;
    let dep = index("dependence", req.dependence.rows, h)?;
    let cal = index("calibration", req.calibration.rows, h)?;
    let query = index("query", req.query, h)?;
    let mut seen = BTreeSet::new();
    for split in [&train, &dep, &cal, &query] {
        for &key in split.keys() {
            if !seen.insert(key) {
                return Err(bad(format!("group ID {key:?} occurs in more than one split")));
            }
        }
    }
    if dep.values().filter(|v| v.len() > 1).count() < MIN_DEPENDENCE_GROUPS || cal.len() < MIN_CALIBRATION_GROUPS {
        return Err(bad(format!("need {MIN_DEPENDENCE_GROUPS} independent dependence groups (at least two rows each) and {MIN_CALIBRATION_GROUPS} separate calibration groups")));
    }
    let mut supported = [0usize; MAX_GROUP_ROWS + 1];
    for v in cal.values() {
        supported[v.len()] += 1;
    }
    for (key, rows) in &query {
        if supported[rows.len()] < MIN_GROUPS_OF_QUERY_SIZE {
            return Err(bad(format!("query group {key:?} has {} rows; need at least {MIN_GROUPS_OF_QUERY_SIZE} separate calibration groups of exactly that size", rows.len())));
        }
    }

    let fitted = MemStore::new();
    let mut opts = ClassifierOpts { n_estimators: 1, ..Default::default() };
    opts.fit.kv = Kv::I16;
    fit_regressor_on(model, req.train.rows.features, req.train.targets, req.train.targets.len(), h, Box::new(fitted.clone()), &opts, &[])?;
    let b = Bundle::from_source(Box::new(fitted))?;
    let reg = Regressor::open(&b)?;
    let po = PredictOpts { rows_per_pass: 256, ..Default::default() };
    let predict = |r: Rows<'_>| reg.predict(model, &mut IclWeights::Resident, r.features, r.groups.len(), &[0.05, 0.95], &po, &Stats::default());
    let r = predict(req.dependence.rows)?;
    let rho = dependence(&r, req.dependence.targets, &row_scales(&r)?, &dep);
    let r = predict(req.calibration.rows)?;
    let s = row_scales(&r)?;
    let mut scores = Vec::with_capacity(cal.len());
    for ix in cal.values() {
        let (center, scale) = total(&r.mean, &s, ix, rho);
        let actual: f64 = ix.iter().map(|&i| req.calibration.targets[i]).sum();
        let score = (actual - center).abs() / scale;
        if !scale.is_finite() || !score.is_finite() {
            return Err(bad("invalid calibration total or spread"));
        }
        scores.push(score);
    }
    let multiplier = multiplier(&mut scores)?;
    let r = predict(req.query)?;
    let s = row_scales(&r)?;
    let mut groups = Vec::with_capacity(query.len());
    for (group, ix) in query {
        let (prediction, scale) = total(&r.mean, &s, &ix, rho);
        let delta = scale * multiplier;
        let (low90, high90) = (prediction - delta, prediction + delta);
        if !low90.is_finite() || !high90.is_finite() {
            return Err(bad("group interval overflow"));
        }
        groups.push(GroupTotal { group: group.to_string(), rows: ix.len(), prediction, low90, high90 });
    }
    Ok(GroupTotals { rho, calibration_groups: cal.len(), groups })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conformal_rank_is_rounded_up_and_never_forces_a_finite_interval() {
        assert_eq!(multiplier(&mut [1.0; 8]).unwrap_err().kind(), io::ErrorKind::InvalidInput);
        let mut scores: Vec<_> = (1..=100).rev().map(f64::from).collect();
        assert_eq!(multiplier(&mut scores).unwrap(), 91.0);
    }

    #[test]
    fn positive_dependence_widens_totals_and_antisymmetric_residuals_do_not() {
        let n = 24;
        let names: Vec<_> = (0..n).map(|i| format!("g{i}")).collect();
        let g: Groups<'_> = names.iter().enumerate().map(|(i, id)| (id.as_str(), vec![2 * i, 2 * i + 1])).collect();
        let pred = Regression { mean: vec![0.0; 2 * n], ..Default::default() };
        let sd = vec![1.0; 2 * n];
        let alternate = |i| if i % 2 == 0 { -1.0 } else { 1.0 };
        let shared: Vec<_> = (0..2 * n).map(|i| alternate(i / 2)).collect();
        let opposite: Vec<_> = (0..2 * n).map(alternate).collect();
        let rho = dependence(&pred, &shared, &sd, &g);
        assert!((rho - 0.75).abs() < 1e-12);
        assert_eq!(dependence(&pred, &opposite, &sd, &g), 0.0);
        assert_eq!(dependence(&pred, &pred.mean, &sd, &g), 0.0);
        assert!((total(&pred.mean, &sd, &[0, 1], rho).1.powi(2) - 3.5).abs() < 1e-12);
    }
}
