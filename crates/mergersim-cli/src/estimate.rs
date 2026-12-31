use super::*;
use blp::{instrument_basis, Data, Problem, Strategy, Variance::*};

pub fn run(args: &[String]) -> Cli<Value> {
    if !(2..=4).contains(&args.len()) || (args.len() == 4 && args[3] != "joint") {
        return Err("usage: mergersim estimate PRODUCTS SE [AGENTS|- [joint]]".into());
    }
    let variance = match args[1].as_str() {
        "hc0" => Hc0,
        "hc1" => Hc1,
        "hc2" => Hc2,
        "hc3" => Hc3,
        "crv1" => Crv1,
        "crv2" => Crv2,
        "crv3" => Crv3,
        s if s.starts_with("hac:") => Hac(s[4..].parse()?),
        _ => return Err("expected hc0..hc3, crv1..crv3 or hac:LAGS".into()),
    };
    let products = read(&args[0], true, false)?;
    let agents = if let Some(path) = args.get(2).filter(|s| *s != "-") {
        let panel = read(path, true, true)?;
        if !panel.keys().eq(products.keys()) {
            return Err("agent and product market IDs differ".into());
        }
        Some(panel)
    } else {
        None
    };
    let joint = args.len() == 4;
    let n = products.values().map(Vec::len).sum::<usize>();
    let random = if agents.is_some() { 2 } else { 1 };
    let mut markets = vec![];
    let mut zd = vec![];
    let mut zs = vec![];
    for (&year, rows) in &products {
        let mut data = Data {
            p: vec![],
            s: vec![],
            h: vec![],
            x: vec![],
            cost_x: vec![],
            zd: vec![],
            zs: vec![],
            mass: vec![],
            income: vec![],
            tastes: vec![],
            micro: vec![],
        };
        let mut firms = vec![];
        let mut mpd = vec![];
        for r in rows {
            data.p.push(r.num("prices")?);
            data.s.push(r.num("shares")?);
            let hp = r.num("hpwt")?;
            let air = r.num("air")?;
            mpd.push(r.num("mpd")?);
            let x = [1., hp, air, r.num("mpd")?];
            data.x.extend(x);
            zd.extend(x);
            for col in 0..8 {
                zd.push(r.num(&format!("demand_instruments{col}"))?);
            }
            if joint {
                firms.push(r.id("firm_ids")?);
                let w = [1., hp, air, r.num("mpg")?, r.num("space")?, r.num("trend")?];
                data.cost_x.extend(w);
                zs.extend(w);
                for col in 0..12 {
                    zs.push(r.num(&format!("supply_instruments{col}"))?);
                }
            }
        }
        if joint {
            data.h = ownership(&firms);
        }
        if let Some(panel) = &agents {
            for row in &panel[&year] {
                data.mass.push(row.num("weights")?);
                data.income.extend([1., 0.]);
                let node = row.num("nodes3")?;
                for value in &mpd {
                    data.tastes.extend([0., node * value]);
                }
            }
            let total = data.mass.iter().sum::<f64>();
            if !total.is_finite() || total <= 0. || data.mass.iter().any(|&w| w <= 0.) {
                return Err("invalid agent weights".into());
            }
            for w in &mut data.mass {
                *w /= total;
            }
        } else {
            data.mass.push(1.);
            data.income.push(1.);
            data.tastes.resize(rows.len(), 0.);
        }
        markets.push(data);
    }
    let (zd, rd) = instrument_basis(&zd, n)?;
    let (zs, rs) = if joint {
        instrument_basis(&zs, n)?
    } else {
        (vec![], 0)
    };
    let mut start = 0;
    for market in &mut markets {
        let end = start + market.p.len();
        market.zd = zd[start * rd..end * rd].to_vec();
        market.zs = zs[start * rs..end * rs].to_vec();
        start = end;
    }
    let problem = Problem {
        markets,
        random,
        log_cost: false,
        weight: vec![],
    };
    let mut names = vec!["alpha"];
    let mut initial = vec![0.2];
    if agents.is_some() {
        names.push("mpd_nodes3");
        initial.push(0.5);
    }
    names.extend(["intercept", "hpwt", "air", "mpd"]);
    if joint {
        names.extend([
            "cost_intercept",
            "cost_hpwt",
            "cost_air",
            "cost_mpg",
            "cost_space",
            "cost_trend",
        ]);
    }
    initial.resize(names.len(), 0.);
    let fit = problem.fit(&initial, Strategy::Nested, 1e-7, 150)?;
    let se = problem.sandwich(&fit.parameters, &[], variance)?;
    Ok(
        json!({"market_ids":products.keys().collect::<Vec<_>>(),"products":n,"instrument_rank":[rd,rs],
        "initial":initial,"names":names,"parameters":fit.parameters,"variance":args[1],"standard_errors":se.standard_errors,
        "covariance":se.covariance,"clusters":se.clusters,"moments":fit.moments,
        "singular_values":fit.singular_values,"objective":fit.objective,"feasibility":fit.feasibility}),
    )
}
