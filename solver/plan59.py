"""Choose a training layout without using the board label or a solved opponent."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from bridge import executable
from prior31 import compatible, continuation, seeded
from query30 import FAST, TABLE_BUDGET, packed, scale_ranges, search, size_of, working_set
from run import driver_peak, measure, read, write

SAMPLED=executable(FAST.with_name('menu57')/'nlhe/fullcfr/build/fullcfr')


def layouts(game,adaptive):
    # Narrow only future decisions. max_raises also counts the initial bet.
    seen=set()
    for plan,caps in (('frequency',(2,2)),(None,(2,2)),(None,(2,1)),(None,(1,1)),(None,(1,0)),(None,(0,0))):
        if plan and (not adaptive or len(game['abstraction']['turn']['bet_sizes'])<2):
            continue
        cfg=continuation(game,turn_plan=plan,raise_caps=caps)
        signature=(plan,*(cfg['abstraction'][s]['max_raises'] for s in ('turn','river')))
        if signature not in seen:
            yield cfg,dict(turn_plan=plan,raise_caps=caps)
            seen.add(signature)


def estimate(cfg,threads):
    # No updates. The largest regret arrays are still untouched mmap pages.
    # Count their full byte size on top of measured native setup RSS. Round
    # reported GB upwards and reserve space for batches, export and the driver.
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        write(d/'solve.json',cfg)
        args=['solve.json',f'threads={threads}','avg_river=0','eval_every=-1','kr=2','kf=1',
              'iters=0','siso=1','exact_ai=1','batch=1','factor_ai=1']
        cost,rows=measure(d,'estimate',SAMPLED,args,threads)
        h,=[r['setup'] for r in rows if 'setup' in r]
        if rows[-1]['iter']!=0 or h['groups']!=1 or h['lock']!=-1:
            raise ValueError('Unexpected memory probe')
        flop,turn,_=h['rows']
        # Two forward reaches and the backed-up value for each public exit.
        # Sum of flop actions upper bounds the number of public exits.
        batch=51*1456*4*sum(flop)
        choice=49*1456*4*sum(turn) if cfg.get('wide_turn') else 0
        tables=round(h['storage_gb']*1e9)+500_000
        return dict(bytes=cost['rss_bytes']+tables+batch+choice,setup_bytes=cost['rss_bytes'],
                    tables=tables,extra=batch+choice,wall_s=cost['wall_s'],cpu_s=cost['cpu_s'])


def automatic(d,game,threads,seconds,steps,*,ev=False,started_at=None,source=None):
    start=perf_counter() if started_at is None else started_at
    report=dict(probes=[],input_s=perf_counter()-start)
    reserve=min(0.75,seconds/4) if ev else 0.
    def remaining():
        if seconds==0:return 0.
        value=seconds-reserve-(perf_counter()-start)
        if value<=0:raise ValueError('Planning exceeded the solver deadline')
        return round(max(.001,value),6)
    r=game['root']
    allin=min(r['stack'])==0 or r['stack'][r['to_act']]==abs(r['commit'][0]-r['commit'][1])
    engine=None
    if ev:
        from ev63 import ENGINE,export
        if r['street']!='flop':
            raise ValueError('EV display requires a flop')
        if not ENGINE.is_file():
            raise ValueError('Build the EV display with sh build63.sh')
        engine=ENGINE
    if r['street']!='flop' or allin:
        search(d,game,threads,remaining(),steps,ev_engine=engine)
    else:
        game=scale_ranges(game)
        limit=steps or 10000
        for reuse in (True,False):
            size=size_of(game,reuse=reuse)
            needed=working_set(game,tables=size)
            report['reuse_bytes' if reuse else 'packed_bytes']=needed
            if needed<TABLE_BUDGET:
                packed(d,game,threads,remaining(),limit,size,False,reuse,ev_engine=engine)
                break
        else:
            if not SAMPLED.is_file():raise ValueError('Build the sampled solver with sh build57.sh')
            prior='forest' if limit>=20 and compatible(game) else None
            for cfg,opts in layouts(game,adaptive=bool(prior)):
                check=estimate(cfg,threads)
                report['probes'].append(dict(**opts,**check))
                if check['bytes']>=TABLE_BUDGET:continue
                if not seeded(d,game,prior,threads,remaining(),limit,binary=engine or SAMPLED,**opts):
                    raise ValueError('Opening support changed after planning')
                break
            else:
                raise ValueError('The requested flop exceeds the current memory planner even with minimal later betting')
    if ev:
        report['flop_ev']=export(d,reserve)
    if source is not None:
        write(d/'source.json',source)
    candidate=read(d/'candidate.json')
    costs=candidate['cost']
    driver=max(driver_peak(),costs['driver_rss_bytes'])
    native=max([costs['rss_bytes']]+[x['setup_bytes'] for x in report['probes']])
    report.update(method=candidate['method'],updates=candidate['iterations'],requested_s=seconds,
                  driver_rss_bytes=driver,native_rss_bytes=native,peak_bytes=driver+native,
                  elapsed_s=perf_counter()-start)
    write(d/'plan.json',report)
    return report
