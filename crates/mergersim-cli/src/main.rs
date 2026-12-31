use mergersim_core::*;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fs::File,
    io,
};

mod estimate;
type Cli<T> = std::result::Result<T, Box<dyn Error>>;
type Panel = BTreeMap<usize, Vec<Row>>;
struct Row(usize, Value);
impl Row {
    fn field(&self, key: &str) -> Cli<String> {
        match &self.1[key] {
            Value::String(s) if !s.trim().is_empty() => Ok(s.trim().into()),
            Value::Number(n) => Ok(n.to_string()),
            _ => Err(format!("record {} missing or invalid {key}", self.0).into()),
        }
    }
    fn id(&self, key: &str) -> Cli<usize> {
        self.field(key)?
            .parse()
            .map_err(|_| format!("record {} invalid ID {key}", self.0).into())
    }
    fn num(&self, key: &str) -> Cli<f64> {
        self.field(key)?
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("record {} nonfinite or invalid {key}", self.0).into())
    }
}
fn read(path: &str, panel: bool, agents: bool) -> Cli<Panel> {
    let file = File::open(path)?;
    let rows: Vec<Value> = if path.ends_with(".json") {
        serde_json::from_reader(file)?
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(file);
        let header = reader.headers()?.clone();
        if header.iter().collect::<HashSet<_>>().len() != header.len() {
            return Err("duplicate CSV column".into());
        }
        reader
            .records()
            .map(|record| {
                let record = record?;
                Ok(Value::Object(
                    header
                        .iter()
                        .zip(record.iter())
                        .map(|(k, v)| (k.into(), Value::String(v.into())))
                        .collect(),
                ))
            })
            .collect::<Cli<_>>()?
    };
    if rows.is_empty() {
        return Err("empty input".into());
    }
    let mut markets = Panel::new();
    let mut keys = HashSet::new();
    for (i, value) in rows.into_iter().enumerate() {
        let row = Row(i + 1, value);
        let year = if panel { row.id("market_ids")? } else { 0 };
        if panel && !agents && !keys.insert((year, row.id("car_ids")?)) {
            return Err(format!("duplicate product in market {year}, record {}", row.0).into());
        }
        markets.entry(year).or_default().push(row);
    }
    Ok(markets)
}
fn main() {
    match run() {
        Ok(value) => println!("{value}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2)
        }
    }
}
fn run() -> Cli<Value> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "estimate") {
        return estimate::run(&args[1..]);
    }
    if !matches!(args.len(), 1 | 2 | 3 | 6 | 8) {
        return Err(
            "usage: mergersim ALPHA [newton|zeta [FILE [YEAR FROM TO [ALPHA_SE DRAWS]]]]".into(),
        );
    }
    let alpha: f64 = args[0].parse()?;
    let method = match args.get(1).map(String::as_str) {
        None | Some("newton") => Method::Newton,
        Some("zeta") => Method::Zeta,
        _ => return Err("unknown solver".into()),
    };
    let mut year = None;
    let mut merger = None;
    let mut cars = vec![];
    let rows = if args.len() >= 6 {
        let (y, from, to) = (
            args[3].parse()?,
            args[4].parse::<usize>()?,
            args[5].parse::<usize>()?,
        );
        year = Some(y);
        merger = Some((from, to));
        read(&args[2], true, false)?
            .remove(&y)
            .ok_or("market not found")?
    } else if args.len() == 3 {
        read(&args[2], false, false)?.remove(&0).unwrap()
    } else {
        let mut reader = csv::ReaderBuilder::new()
            .has_headers(false)
            .from_reader(io::stdin());
        let mut rows = vec![];
        for (i, r) in reader.records().enumerate() {
            let r = r?;
            if r.len() != 5 {
                return Err("expected price,share,pre,post,saving without header".into());
            }
            rows.push(Row(
                i + 1,
                json!({"price":&r[0],"share":&r[1],"pre":&r[2],"post":&r[3],"saving":&r[4]}),
            ));
        }
        rows
    };
    let (mut p, mut s, mut pre, mut post, mut savings) = (vec![], vec![], vec![], vec![], vec![]);
    for row in rows {
        if let Some((from, to)) = merger {
            let firm = row.id("firm_ids")?;
            cars.push(row.id("car_ids")?);
            p.push(row.num("prices")?);
            s.push(row.num("shares")?);
            pre.push(firm);
            post.push(if firm == from { to } else { firm });
            savings.push(0.);
        } else {
            p.push(row.num("price")?);
            s.push(row.num("share")?);
            pre.push(row.id("pre")?);
            post.push(row.id("post")?);
            savings.push(row.num("saving")?);
        }
    }
    if let Some((from, to)) = merger {
        if from == to || !pre.contains(&from) || !pre.contains(&to) {
            return Err("merger requires two distinct firms present in the market".into());
        }
    }
    let d = Demand::logit(&p, &s, alpha)?;
    if args.len() == 8 {
        let se: f64 = args[6].parse()?;
        let draws = args[7].parse()?;
        if !(se.is_finite() && se > 0.) {
            return Err("expected positive standard error".into());
        }
        let pre = ownership(&pre);
        let post = ownership(&post);
        let margins: Vec<_> = pre
            .chunks_exact(s.len())
            .map(|h| 1. / (1. - h.iter().zip(&s).map(|(a, b)| a * b).sum::<f64>()))
            .collect();
        let nonpositive = p
            .iter()
            .zip(&margins)
            .filter(|(x, m)| **x <= **m / alpha)
            .count();
        let intervals = bootstrap::intervals(&[alpha], &[se], draws, 0.95, 1995, 4, |t| {
            let demand = Demand::logit(&p, &s, t[0])?;
            let market = Market {
                demand: &demand,
                price: &p,
                pre: &pre,
                post: &post,
            };
            let cost: Vec<_> = p.iter().zip(&margins).map(|(x, m)| x - m / t[0]).collect();
            let o = market.simulate_costs(
                &cost,
                &cost,
                Options {
                    method,
                    ..Options::default()
                },
            )?;
            Ok(vec![o.delta_cs, o.delta_ps, 1. / t[0]])
        })?;
        let bounds = |i: usize| [intervals[i].low, intervals[i].median, intervals[i].high];
        return Ok(
            json!({"market_ids":year,"merger":merger,"alpha":alpha,"alpha_se":se,"seed":1995,
            "draws":draws,"method":format!("{method:?}"),"level":0.95,"nonpositive_baseline_costs":nonpositive,
            "delta_cs":bounds(0),"delta_ps":bounds(1),"inverse_alpha":bounds(2)}),
        );
    }
    let market = Market {
        demand: &d,
        price: &p,
        pre: &ownership(&pre),
        post: &ownership(&post),
    };
    let inside = s.iter().sum::<f64>();
    let screen = market.screen(&s.iter().map(|v| v / inside).collect::<Vec<_>>(), &savings)?;
    let o = market.simulate(
        &savings,
        Options {
            method,
            ..Options::default()
        },
    )?;
    Ok(json!({
        "market_ids":year,"car_ids":cars,"alpha":alpha,"method":format!("{method:?}"),
        "pre_price":p,"pre_share":s,"pre_firm":pre,"post_firm":post,"savings":savings,
        "hhi":screen.hhi,"delta_hhi":screen.delta_hhi,"diversion":screen.diversion,
        "guppi":screen.guppi,"upp":screen.upp,"ipr":screen.ipr,"cmcr":screen.cmcr,
        "pass_through":screen.pass_through,"price":o.price,"quantity":o.quantity,"cost":o.cost,
        "delta_cs":o.delta_cs,"delta_ps":o.delta_ps,"residuals":o.residuals
    }))
}
