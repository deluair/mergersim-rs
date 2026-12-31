use mergersim_core::*;
use std::io::{self, BufRead};
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let alpha = args
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or("usage: mergersim ALPHA [newton|zeta] < market.csv")?;
    let method = match args.next().as_deref() {
        None | Some("newton") => Method::Newton,
        Some("zeta") => Method::Zeta,
        _ => return Err("unknown solver"),
    };
    if args.next().is_some() {
        return Err("extra arguments");
    }
    let mut p = vec![];
    let mut s = vec![];
    let mut pre = Vec::<usize>::new();
    let mut post = pre.clone();
    let mut savings = vec![];
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|_| "read error")?;
        let row: Vec<_> = line.split(',').map(str::trim).collect();
        if row.len() != 5 {
            return Err("expected price,share,pre,post,saving without header");
        }
        p.push(row[0].parse().map_err(|_| "invalid price")?);
        s.push(row[1].parse().map_err(|_| "invalid share")?);
        pre.push(row[2].parse().map_err(|_| "invalid pre firm")?);
        post.push(row[3].parse().map_err(|_| "invalid post firm")?);
        savings.push(row[4].parse().map_err(|_| "invalid saving")?)
    }
    let d = Demand::logit(&p, &s, alpha)?;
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
    println!(
        concat!(
            "{{\"alpha\":{},\"method\":\"{:?}\",\"pre_price\":{:?},\"pre_share\":{:?},",
            "\"pre_firm\":{:?},\"post_firm\":{:?},\"savings\":{:?},",
            "\"hhi\":{},\"delta_hhi\":{},\"diversion\":{:?},\"guppi\":{:?},",
            "\"upp\":{:?},\"ipr\":{:?},\"cmcr\":{:?},\"pass_through\":{:?},",
            "\"price\":{:?},\"quantity\":{:?},\"cost\":{:?},",
            "\"delta_cs\":{},\"delta_ps\":{},\"residuals\":{:?}}}"
        ),
        alpha,
        method,
        p,
        s,
        pre,
        post,
        savings,
        screen.hhi,
        screen.delta_hhi,
        screen.diversion,
        screen.guppi,
        screen.upp,
        screen.ipr,
        screen.cmcr,
        screen.pass_through,
        o.price,
        o.quantity,
        o.cost,
        o.delta_cs,
        o.delta_ps,
        o.residuals
    );
    Ok(())
}
