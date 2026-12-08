use std::io::{self, Read};
use tabicl_anywhere::csv::{parse, Schema};
use tabicl_anywhere::grouped::{fit_predict_group_totals, Observed, Request, Rows, MAX_FEATURES, MAX_ROWS};
use tabicl_anywhere::model::{Load, Model};
use tabicl_anywhere::store::Bundle;

const CSV_BYTES: u64 = 4 * 1024 * 1024;
const USAGE: &str = "group-intervals WEIGHTS TRAIN.csv DEPENDENCE.csv CALIBRATION.csv QUERY.csv --target Y --group ID";

fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s.into())
}

struct Csv {
    cells: Vec<Vec<String>>,
    groups: Vec<String>,
    labels: Vec<f64>,
}

impl Csv {
    fn open(path: &str, group: &str, target: &str, labeled: bool) -> io::Result<Self> {
        let mut text = String::new();
        std::fs::File::open(path)?.take(CSV_BYTES + 1).read_to_string(&mut text)?;
        if text.len() as u64 > CSV_BYTES {
            return Err(bad(format!("{path}: 4 MiB CSV limit")));
        }
        let mut cells = parse(&text);
        let Some(head) = cells.first() else { return Err(bad(format!("{path}: empty CSV"))) };
        if !(2..=MAX_ROWS + 1).contains(&cells.len()) || head.len() > MAX_FEATURES + 1 + usize::from(labeled) || cells.iter().any(|r| r.len() != head.len()) {
            return Err(bad(format!("{path}: expected at most {MAX_ROWS} data rows and {MAX_FEATURES} features with consistent column counts")));
        }
        let index = |name: &str| {
            let mut hits = head.iter().enumerate().filter(|(_, v)| v.trim() == name);
            let first = hits.next().map(|(i, _)| i);
            if hits.next().is_some() {
                Err(bad(format!("{path}: repeated column {name:?}")))
            } else {
                Ok(first)
            }
        };
        let g = index(group)?.ok_or_else(|| bad(format!("{path}: no group column {group:?}")))?;
        let labels = match (labeled, index(target)?) {
            (true, Some(i)) => cells[1..]
                .iter()
                .enumerate()
                .map(|(r, row)| row[i].trim().parse::<f64>().ok().filter(|v| (*v as f32).is_finite()).ok_or_else(|| bad(format!("{path}: row {} requires a finite observed target", r + 2))))
                .collect::<io::Result<_>>()?,
            (false, None) => Vec::new(),
            (true, None) => return Err(bad(format!("{path}: target column {target:?} is required"))),
            (false, Some(_)) => return Err(bad(format!("{path}: query must not contain the target column {target:?}"))),
        };
        cells[0].remove(g);
        let groups = cells[1..].iter_mut().map(|r| r.remove(g)).collect();
        Ok(Self { cells, groups, labels })
    }
}

fn cell(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn run(args: &[String]) -> io::Result<()> {
    let Some((fixed, options)) = args.split_at_checked(5) else { return Err(bad(USAGE)) };
    let mut group = None;
    let mut target = None;
    for pair in options.chunks(2) {
        let [flag, name] = pair else { return Err(bad(USAGE)) };
        match flag.as_str() {
            "--group" if group.is_none() => group = Some(name.as_str().trim()),
            "--target" if target.is_none() => target = Some(name.as_str().trim()),
            "--threads" => (), // applied by main, as in the other commands
            _ => return Err(bad(USAGE)),
        }
    }
    let (Some(group), Some(target)) = (group, target) else { return Err(bad(USAGE)) };
    if target.is_empty() || group.is_empty() || target == group {
        return Err(bad("group and target column names must be nonempty and different"));
    }
    let train = Csv::open(&fixed[1], group, target, true)?;
    let dep = Csv::open(&fixed[2], group, target, true)?;
    let cal = Csv::open(&fixed[3], group, target, true)?;
    let q = Csv::open(&fixed[4], group, target, false)?;
    let (schema, train_x, _) = Schema::learn_numeric(&train.cells, target)?;
    let x = [train_x, schema.features(&dep.cells)?, schema.features(&cal.cells)?, schema.features(&q.cells)?];
    let csvs = [&train, &dep, &cal, &q];
    let ids = csvs.map(|c| c.groups.iter().map(String::as_str).collect::<Vec<_>>());
    let rows = |i: usize| Rows { features: &x[i], groups: &ids[i] };
    let observed = |i| Observed { rows: rows(i), targets: &csvs[i].labels };
    let m = Model::load(&Bundle::open(&fixed[0])?, Load::Fit)?;
    let out = fit_predict_group_totals(&m, Request { features_per_row: schema.columns.len(), train: observed(0), dependence: observed(1), calibration: observed(2), query: rows(3) })?;
    eprintln!("Experimental totals, nominal 90% on comparable groups only; rho={:.3}, {} separate calibration groups", out.rho, out.calibration_groups);
    println!("group,rows,prediction,low90,high90");
    for t in out.groups {
        println!("{},{},{:.6},{:.6},{:.6}", cell(&t.group), t.rows, t.prediction, t.low90, t.high90);
    }
    Ok(())
}
