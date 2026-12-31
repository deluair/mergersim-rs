use mergersim_core::{blp::*, *};
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7 * (1. + b.abs()), "{a} != {b}")
}
fn derivative(d: &Demand, p: &[f64]) {
    let e = d.evaluate(p).unwrap();
    for j in 0..p.len() {
        let mut x = p.to_vec();
        x[j] += 1e-5;
        let u = d.evaluate(&x).unwrap();
        x[j] -= 2e-5;
        let l = d.evaluate(&x).unwrap();
        for i in 0..p.len() {
            close(e.jac[i * p.len() + j], (u.q[i] - l.q[i]) / 2e-5)
        }
    }
}
#[test]
fn two_level_and_single_nest() {
    let p = [2., 3., 4., 5.];
    let s = [0.12, 0.1, 0.2, 0.23];
    for (u, l) in [(0., 0.), (0.3, 0.3), (0.3, 0.7)] {
        let d = Demand::nested(&p, &s, 1.2, &[1, 1, 1, 2], &[0, 0, 1, 0], u, l).unwrap();
        for (x, y) in d.evaluate(&p).unwrap().q.into_iter().zip(s) {
            close(x, y)
        }
        derivative(&d, &[2.1, 3.2, 4., 5.]);
        let market = Market {
            price: &p,
            demand: &d,
            pre: &ownership(&[1, 2, 3, 4]),
            post: &ownership(&[1, 1, 3, 4]),
        };
        let solve = |method| {
            market
                .simulate(
                    &[0.; 4],
                    Options {
                        method,
                        ..Default::default()
                    },
                )
                .unwrap()
        };
        let n = solve(Method::Newton);
        let z = solve(Method::Zeta);
        for (x, y) in n.price.into_iter().zip(z.price) {
            close(x, y)
        }
        assert!(n.delta_cs < 0. && n.delta_ps > 0.);
    }
}
#[test]
fn budget_and_elasticities() {
    let p = [3., 4., 5.];
    let w = [0.3, 0.2, 0.5];
    let d = Demand::pcaids(&p, &w, 100., 0, -2.).unwrap();
    let e = d.evaluate(&p).unwrap();
    close(e.jac[0] * p[0] / e.q[0], -2.);
    for beta in [vec![0.; 3], vec![0.1, -0.02, -0.08]] {
        let mut a = d.clone();
        if let Demand::Aids { beta: b, .. } = &mut a {
            *b = beta
        }
        let x = [3.1, 4.2, 4.8];
        derivative(&a, &x);
        close(
            a.evaluate(&x)
                .unwrap()
                .q
                .iter()
                .zip(x)
                .map(|(q, p)| q * p)
                .sum(),
            100.,
        );
        close(a.consumer_change(&p, &[6., 8., 10.]).unwrap(), -100.)
    }
    for log in [false, true] {
        let a = Demand::elasticities(
            &p,
            &w,
            &[-2., 0.2, 0.1, 0.1, -1.8, 0.3, 0.2, 0.2, -1.5],
            log,
        )
        .unwrap();
        derivative(&a, &[3.1, 4.2, 4.8])
    }
}
#[test]
fn screens_and_divestiture() {
    let p = [4., 4.];
    let d = Demand::elasticities(&p, &[2., 2.], &[-2., 0.5, 0.5, -2.], false).unwrap();
    let pre = ownership(&[1, 2]);
    let post = ownership(&[1, 1]);
    let m = Market {
        price: &p,
        demand: &d,
        pre: &pre,
        post: &post,
    };
    let s = m.screen(&[0.5, 0.5], &[0., 0.]).unwrap();
    close(s.hhi, 5000.);
    close(s.delta_hhi, 5000.);
    close(s.diversion[1], 0.25);
    close(s.upp[0], 0.5);
    close(s.guppi[0], 0.125);
    close(s.cmcr[0], 1. / 3.);
    close(s.pass_through[0], 2. / 3.9375);
    let o = m.simulate(&[0., 0.], Default::default()).unwrap();
    close(o.price[0], 4. * (1. + s.ipr[0]));
    let flat = m.simulate(&[2. / 3.; 2], Default::default()).unwrap();
    close(flat.price[0], 4.);
    let div = Market {
        pre: &post,
        post: &pre,
        ..m
    };
    assert!(div.simulate(&[0.; 2], Default::default()).unwrap().price[0] < 4.);
    let h = partial(&[1., 0., 0., 1.], &[1., 0.2, 0., 0.8], 2).unwrap();
    close(mhhi(&[0.5, 0.5], &h).unwrap(), 5500.)
}
#[test]
fn quantity_competition_and_exit() {
    let c = cournot(&[10.; 3], &[1.; 9], &[1., 1., 12.], &ownership(&[0, 1, 2])).unwrap();
    close(c.quantity[0], 3.);
    close(c.quantity[2], 0.);
    close(c.cs, 18.);
    close(c.ps, 18.)
}
#[test]
fn kernel_tail() {
    for n in 1..34 {
        let a: Vec<_> = (0..n * n).map(|i| i as f64 / 13.).collect();
        let m: Vec<_> = (0..n).map(|i| i as f64 / 3.).collect();
        let mut r = vec![0.; n];
        kernel::residual(&a, &m, &m, &mut r);
        for i in 0..n {
            close(
                r[i],
                m[i] + (0..n).map(|j| m[j] * a[i * n + j]).sum::<f64>(),
            )
        }
    }
}
#[test]
fn bootstrap_is_schedule_independent() {
    let run = |threads| {
        bootstrap::intervals(
            &[1., 2.],
            &[1., 0., 0.3, 1.],
            10000,
            0.95,
            123,
            threads,
            |x| Ok(x.to_vec()),
        )
        .unwrap()
    };
    let a = run(1);
    assert_eq!(a, run(4));
    assert!((a[0].low + 0.96).abs() < 0.1 && (a[1].median - 2.).abs() < 0.05);
    assert!(bootstrap::intervals(&[1.], &[1.], 10, 0.95, 1, 1, |_| Err("failure")).is_err())
}
fn problem() -> Problem {
    let p = vec![3., 4., 5.];
    let s = vec![0.2, 0.25, 0.1];
    let out: f64 = 0.45;
    let x = s.iter().zip(&p).map(|(v, p)| (v / out).ln() + p).collect();
    let cost_x = s.iter().zip(&p).map(|(v, p)| p - 1. / (1. - v)).collect();
    let m = Data {
        p,
        s,
        h: ownership(&[0, 1, 2]),
        x,
        cost_x,
        zd: vec![1., 0., 0., 1., 0., 0.],
        zs: vec![1.; 3],
        mass: vec![1.],
        income: vec![1.],
        tastes: vec![0.; 3],
        micro: vec![
            Micro {
                second: false,
                weights: vec![1., 1., 1., 0.],
                values: vec![1., 0., 0., 0.],
                target: 0.2 / 0.55,
            },
            Micro {
                second: true,
                weights: (0..16).map(|i| f64::from(i < 4)).collect(),
                values: (0..16).map(|i| f64::from(i == 1)).collect(),
                target: 0.25 / 0.8,
            },
        ],
    };
    Problem {
        markets: vec![m],
        random: 1,
        log_cost: false,
        weight: vec![],
    }
}
#[test]
fn simultaneous_supply_micro_mpec() {
    let p = problem();
    for strategy in [Strategy::Nested, Strategy::Mpec] {
        let fit = p.fit(&[0.85, 0.9, 1.1], strategy, 1e-9, 150).unwrap();
        for x in fit.parameters {
            close(x, 1.)
        }
        for g in fit.moments {
            close(g, 0.)
        }
        assert!(fit.feasibility < 1e-8)
    }
    let iv = p.optimal(&[0.8, 0.7, 0.6], &[problem()]).unwrap();
    assert_eq!(iv.len(), 18);
    assert!(iv.iter().all(|x| x.is_finite()))
}
#[test]
fn heterogeneous_share_inversion() {
    let mut m = problem().markets.remove(0);
    m.mass = vec![0.3, 0.7];
    m.income = vec![1., -0.2, 1., 0.4];
    m.tastes = (0..12).map(|i| i as f64 / 20.).collect();
    let d = m.demand(&[1.2, 0.3]).unwrap();
    derivative(&d, &m.p);
    for (x, y) in d.evaluate(&m.p).unwrap().q.into_iter().zip(m.s) {
        close(x, y)
    }
}
#[test]
fn instruments_and_rejections() {
    assert_eq!(
        differentiation(&[1, 1, 2], &[1., 2., 4.], None).unwrap(),
        [1., 9., 1., 4., 0., 13.]
    );
    assert_eq!(
        differentiation(&[1, 1, 2], &[1., 2., 4.], Some(&[2.])).unwrap(),
        [1., 0., 1., 0., 0., 0.]
    );
    assert!(Demand::logit(&[1.], &[1.], 1.).is_err());
    assert!(Demand::logit(&[1.], &[0.2], f64::NAN).is_err());
    assert!(problem()
        .fit(&[1., 1.], Strategy::Nested, 1e-8, 20)
        .is_err())
}
#[test]
fn feasible_instruments_and_two_step() {
    let mut p = problem();
    let r = p
        .realization(&[1., 1., 1.], &[0.; 6], Options::default())
        .unwrap();
    for (a, b) in r.markets[0].s.iter().zip(&p.markets[0].s) {
        close(*a, *b)
    }
    let base = p.markets.pop().unwrap();
    for i in 0..12 {
        let mut m = base.clone();
        m.micro.clear();
        let x = i as f64;
        m.x[0] += 0.02 * x.sin();
        m.x[1] += 0.04 * (2. * x).cos();
        m.cost_x[2] += 0.03 * (3. * x).sin();
        p.markets.push(m)
    }
    let f = p
        .two_step(&[1., 1., 1.], Strategy::Nested, 1e-8, 100, &[], true)
        .unwrap();
    assert!(f.standard_errors.iter().all(|&x| x > 0. && x < 0.2));
    close(
        local_scales(&[(&[1., 2., 4.], 3)]).unwrap()[0],
        (14f64 / 3.).sqrt(),
    )
}
#[test]
fn mixed_equilibrium_and_pass_through() {
    let mut m = problem().markets.remove(0);
    m.mass = vec![0.3, 0.7];
    m.income = vec![1., -0.2, 1., 0.4];
    m.tastes = (0..12).map(|i| i as f64 / 20.).collect();
    let d = m.demand(&[1.2, 0.3]).unwrap();
    let market = Market {
        demand: &d,
        price: &m.p,
        pre: &m.h,
        post: &ownership(&[1, 1, 2]),
    };
    let screen = market.screen(&[0.4, 0.4, 0.2], &[0.; 3]).unwrap();
    let z = market
        .simulate(
            &[0.; 3],
            Options {
                method: Method::Zeta,
                ..Default::default()
            },
        )
        .unwrap();
    let newton = market.simulate(&[0.; 3], Options::default()).unwrap();
    for (x, y) in z.price.iter().zip(newton.price) {
        close(*x, y)
    }
    let unchanged = Market {
        post: &m.h,
        ..market
    };
    for j in 0..3 {
        let solve = |amount| {
            let mut s = [0.; 3];
            s[j] = amount;
            unchanged
                .simulate(
                    &s,
                    Options {
                        tol: 1e-14,
                        ..Default::default()
                    },
                )
                .unwrap()
        };
        let down = solve(1e-4);
        let up = solve(-1e-4);
        for i in 0..3 {
            close(
                (up.price[i] - down.price[i]) / 2e-4,
                screen.pass_through[3 * i + j],
            )
        }
    }
    assert!(market
        .simulate(
            &[0.; 3],
            Options {
                limit: 0,
                ..Default::default()
            }
        )
        .is_err());
}
#[test]
fn merger_bootstrap() {
    let m = problem().markets.remove(0);
    let post = ownership(&[1, 1, 2]);
    let ci = bootstrap::intervals(&[1.], &[0.04], 10000, 0.95, 19, 4, |x| {
        let d = Demand::logit(&m.p, &m.s, x[0])?;
        let market = Market {
            price: &m.p,
            demand: &d,
            pre: &m.h,
            post: &post,
        };
        let o = market.simulate(
            &[0.; 3],
            Options {
                method: Method::Zeta,
                ..Default::default()
            },
        )?;
        Ok(vec![o.price[0], o.delta_cs, o.delta_ps])
    })
    .unwrap();
    assert!(ci[0].low > 3. && ci[0].high > ci[0].low && ci[1].high < 0. && ci[2].low > 0.);
}
#[test]
fn estimate_random_taste_dispersion() {
    let mut m = problem().markets.remove(0);
    m.mass = vec![0.5, 0.5];
    m.income = vec![1., 0., 1., 0.];
    m.tastes = vec![0., -1., 0., 0., 0., 2., 0., 1., 0., 0., 0., -2.];
    m.x = vec![1., 1., 1.];
    m.cost_x.clear();
    m.zs.clear();
    m.micro.clear();
    m.zd = ownership(&[0, 1, 2]);
    let agents = vec![
        Agent {
            weight: 0.5,
            alpha: 1.,
            utility: vec![0.6, 1., 1.8],
        },
        Agent {
            weight: 0.5,
            alpha: 1.,
            utility: vec![1.4, 1., 0.2],
        },
    ];
    m.s = Demand::Mixed(agents).evaluate(&m.p).unwrap().q;
    let p = Problem {
        markets: vec![m],
        random: 2,
        log_cost: false,
        weight: vec![],
    };
    for s in [Strategy::Nested, Strategy::Mpec] {
        let fit = p.fit(&[0.95, 0.35, 0.9], s, 1e-9, 100).unwrap();
        for (a, b) in fit.parameters.iter().zip([1., 0.4, 1.]) {
            close(*a, b)
        }
    }
    assert_eq!(
        bootstrap::cholesky(&[4., 2., 2., 2.], 2).unwrap(),
        [2., 0., 1., 1.]
    );
    assert!(bootstrap::cholesky(&[1., 2., 2., 1.], 2).is_err())
}
