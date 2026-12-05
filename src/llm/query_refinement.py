"""M6.2.2: bounded synthetic trend facts and explicit query scope.
No new clinical inference; no model-generated text is rendered.
"""
import re
from .verified_agent import (
    EVENTS, SYN, STATES, WRISTS, build_catalog, complete_pages, integer,
    lookup, num, task_wrist, render,
)

TOOL = 'get_longitudinal_trend'
ANOMALIES_TOOL = 'get_anomalies'
QUALITY_TOOL = 'get_signal_quality'
MAX_RANGE = 30
MAX_ATOMIC_EVENTS = 20
MAX_ATOMIC_QUALITY_SESSIONS = 30
VERSION = 'M6.2.2_ATOMIC_TREND'
ROLES = {'CALIBRATION': ('kalibrasyon', 'calibration'), 'MONITORING': ('izlem', 'monitoring')}


def query_scope(question):
    q = question.translate(str.maketrans({'İ':'i','I':'ı'})).lower().replace('\\.', '.')
    q = re.sub(r'\s+', ' ', q.strip('* ').strip()).rstrip('?!., ')
    # Only a single explicit range with a trend/status intent; do not swallow mixed clinical questions.
    m = re.fullmatch(r'(\d{1,6})\.?\s*(?:ile|ve|[-–—])\s*(\d{1,6})\.?\s*(?:arasındaki oturumlarda|oturumları arasında|oturum arasında|arası oturumlarda|arası)\s*(?:nasıl bir değişim oldu|ne oldu|ne değişti|hareket değişimleri neler|durum neydi|sapma nasıl değişti|trend nasıldı|özetle|hareket değişimini özetle)', q)
    if m:
        return 'TREND_RANGE', (int(m[1]), int(m[2]))
    if re.fullmatch(r'(?:hareket özelliklerimdeki |hareket |kişisel referanstan |sürekli )?sapma(?:m)? (?:ne zaman|hangi oturumda) doğrulandı', q):
        return 'EPISODE_CONFIRMATION', None
    # Explicit longitudinal question families, not general substring routing.
    # Keep compound/clinical requests on the existing verified-agent path.
    if re.fullmatch(r'(?:(?:hareketlerimdeki|hareket özelliklerimdeki|kişisel referanstan) )?(?:sürekli |süreklilik gösteren )?sapma(?:nın|mın) (?:başlangıcı ve doğrulanması|başlangıcı ve doğrulama zamanı|ilk tespiti ve doğrulanması)(?: hakkında bilgi verir misin| hakkında bilgi ver| nedir| hangi oturumlarda oldu| ne zaman oldu)?', q):
        return 'EPISODE_CONFIRMATION', None
    if re.fullmatch(r'(?:son|en son) (?:geçerli|uygun) (?:hareket |rms )?karşılaştırma(?:sı|m|mız)? (?:hangi oturumda(?: yapıldı| gerçekleşti)?|kaçıncı oturumda(?: yapıldı| gerçekleşti)?)', q):
        return 'LATEST_ELIGIBLE', None
    return None, None


def _state(r):
    state = (r.get('longitudinal') or {}).get('status', r['status'])
    if state not in STATES:
        raise ValueError('Unknown longitudinal state')
    eligible = r.get('motion_comparison_eligible')
    quality = r.get('quality_status')
    if type(eligible) is not bool or (eligible and quality != 'NO_ISSUE_DETECTED'):
        raise ValueError('Invalid quality evidence')
    if state == 'QUALITY_BLOCKED' and eligible:
        raise ValueError('Contradictory quality state')
    return state


def _history(pages):
    if not pages: return None
    first = pages[0]
    if any(p.get('selection','MONITORING_HISTORY') != 'MONITORING_HISTORY' or p.get('requested_session_index') is not None or any(p.get(k)!=first.get(k) for k in ('task','wrist','episodes','episode_count')) for p in pages):
        raise ValueError('History scope mismatch')
    rows = complete_pages(pages)
    if rows is None: return None
    ix = [integer(r['session_index']) for r in rows]
    if ix != sorted(set(ix)) or any(i<1 for i in ix) or any(r['session_role']!='MONITORING' for r in rows):
        raise ValueError('Invalid history chronology')
    for r in rows: _state(r)
    return rows


def _line(r,lang='tr'):
    state = _state(r)
    text = lookup(STATES,state,lang)
    increasing = (r.get('longitudinal') or {}).get('trend',{}).get('status')=='INCREASING_DEVIATION_MAGNITUDE'
    if increasing and r['motion_comparison_eligible'] is True:
        text += '; sapma büyüklüğü artıyor' if lang=='tr' else '; deviation magnitude increasing'
    return text


def _groups(rows,lang='tr'):
    groups=[]
    for r in rows:
        i=r['session_index']; text=_line(r,lang)
        if groups and groups[-1][1]+1==i and groups[-1][2]==text: groups[-1][1]=i
        else: groups.append([i,i,text])
    return groups


def _episodes(page,rows):
    eps=page.get('episodes',[])
    if not isinstance(eps,list) or integer(page['episode_count'])!=len(eps): return None
    by_index={r['session_index']:r for r in rows}; seen=set(); out=[]
    for ep in eps:
        eid=ep['episode_id']; a=integer(ep['first_deviation_session']); b=integer(ep['confirmed_at_session']); c=ep.get('closed_at_session')
        if not isinstance(eid,str) or not re.fullmatch(r'EP\d{1,10}',eid) or eid in seen or not a<=b or a not in by_index or b not in by_index or _state(by_index[b])!='PERSISTENT_DEVIATION': raise ValueError('Invalid episode evidence')
        if c is not None and (integer(c)<b or c not in by_index): raise ValueError('Invalid episode closure')
        seen.add(eid); out.append((eid,a,b,c,ep.get('closure_reason')))
    return out


def _atomic_anomaly_facts(rows, lang='tr'):
    """Decompose complete finalized get_anomalies rows into atomic event and count facts."""
    if len({r['event_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate event')
    def L(tr, en): return tr if lang == 'tr' else en
    facts, populations = {}, {}

    def put(key, text, members):
        if key in facts:
            raise ValueError('Duplicate atomic ID')
        facts[key] = {'text': text, 'source_tool': ANOMALIES_TOOL}
        populations[key] = sorted(r['event_id'] for r in members)

    for idx, r in enumerate(rows, 1):
        kind = r['event_type']
        if kind not in EVENTS or r.get('status') != 'FINALIZED':
            raise ValueError('Unexpected event')
        if r.get('clinical_interpretation_allowed') is True:
            raise ValueError('Invalid clinical flag')
        label = task_wrist(r, lang)
        a, b = r['start_time'], r['end_time']
        num(a); num(b)
        if not 0 <= a <= b:
            raise ValueError('Invalid event interval')
        if len(rows) <= MAX_ATOMIC_EVENTS:
            w_short = 'left' if r['wrist'] == 'LeftWrist' else 'right'
            text = f"{label}: {lookup(EVENTS, kind, lang)} ({num(a)}–{num(b)} s)."
            if r.get('session_index') is not None:
                text += L(f" Oturum {integer(r['session_index'])}.", f" Session {integer(r['session_index'])}.")
            if kind == 'IMPULSIVE_ARTIFACT':
                text += L(" Algoritmik sinyal kalitesi bulgusu; doğrulanmış sensör arızası değildir.",
                          " Algorithmic signal-quality finding, not confirmed sensor failure.")
            if r.get('annotation', {}).get('interpretation_status') == 'POTENTIALLY_CONFOUNDED':
                text += L(" Hareket yorumu olası karıştırıcı nedeniyle kısıtlıdır.",
                          " Motion interpretation is restricted by a potential confounder.")
            put(f"event_{idx}_{kind.lower()}_{w_short}", text, [r])

    put('event_count', L(f"Tespit edilen olay sayısı: {len(rows)}.", f"Detected event count: {len(rows)}."), rows)
    for kind in EVENTS:
        matched = [r for r in rows if r['event_type'] == kind]
        kname = lookup(EVENTS, kind, lang)
        put(f"count_type_{kind.lower()}",
            L(f"Tespit edilen olay sayısı ({kname}): {len(matched)}.",
              f"Detected event count ({kname}): {len(matched)}."), matched)
        if matched:
            excl = [r for r in rows if r['event_type'] != kind]
            put(f"count_excl_{kind.lower()}",
                L(f"Tespit edilen olay sayısı ({kname} hariç): {len(excl)}.",
                  f"Detected event count (excluding {kname}): {len(excl)}."), excl)
    for wrist, w_short in (('LeftWrist', 'left'), ('RightWrist', 'right')):
        w_rows = [r for r in rows if r['wrist'] == wrist]
        wname = lookup(WRISTS, wrist, lang)
        put(f"count_wrist_{w_short}",
            L(f"Tespit edilen olay sayısı ({wname}): {len(w_rows)}.",
              f"Detected event count ({wname}): {len(w_rows)}."), w_rows)
        w_types = [k for k in EVENTS if any(r['event_type'] == k for r in w_rows)]
        for kind in w_types:
            kname = lookup(EVENTS, kind, lang)
            matched = [r for r in w_rows if r['event_type'] == kind]
            put(f"count_{w_short}_{kind.lower()}",
                L(f"Tespit edilen olay sayısı ({wname}, {kname}): {len(matched)}.",
                  f"Detected event count ({wname}, {kname}): {len(matched)}."), matched)
            if len(w_types) > 1:
                excl = [r for r in w_rows if r['event_type'] != kind]
                put(f"count_{w_short}_excl_{kind.lower()}",
                    L(f"Tespit edilen olay sayısı ({wname}, {kname} hariç): {len(excl)}.",
                      f"Detected event count ({wname}, excluding {kname}): {len(excl)}."), excl)
    return facts, populations


def _atomic_quality_facts(rows, lang='tr'):
    """Decompose complete synthetic get_signal_quality rows into per-session quality facts."""
    ix = [integer(r['session_index']) for r in rows]
    if ix != sorted(set(ix)) or any(i < 1 for i in ix):
        raise ValueError('Invalid quality chronology')
    facts = {}
    if len(rows) > MAX_ATOMIC_QUALITY_SESSIONS:
        return facts
    for r in rows:
        i = r['session_index']
        status = r.get('status')
        if status not in STATES:
            raise ValueError('Unknown quality state')
        role = r.get('session_role')
        if role is not None and role not in ROLES:
            raise ValueError('Unknown session role')
        role_tag = f" ({ROLES[role][lang == 'en']})" if role is not None else ''
        text = (f"Oturum {i}{role_tag} sinyal kalitesi: {lookup(STATES, status, lang)}."
                if lang == 'tr' else
                f"Session {i}{role_tag} signal-quality status: {lookup(STATES, status, lang)}.")
        facts[f"quality_session_{i}"] = {'text': text, 'source_tool': QUALITY_TOOL}
    return facts


def build_atomic_catalog_with_populations(result, lang='tr'):
    catalog = build_catalog(result, lang)  # existing scope and provenance checks
    populations = {}
    if 'anomalies' in catalog:
        apages = [e['data'] for e in result['evidence']
                  if e['tool'] == ANOMALIES_TOOL and e['status'] == 'OK' and isinstance(e.get('data'), dict)]
        arows = complete_pages(apages)
        if arows is not None and all(p.get('coverage_complete') is True for p in apages):
            afacts, apops = _atomic_anomaly_facts(arows, lang)
            del catalog['anomalies']
            for k, v in afacts.items():
                if k in catalog:
                    raise ValueError('Duplicate atomic ID')
                catalog[k] = v
            populations.update(apops)
    if result['data_origin'] == SYN and 'quality' in catalog:
        qpages = [e['data'] for e in result['evidence']
                  if e['tool'] == QUALITY_TOOL and e['status'] == 'OK' and isinstance(e.get('data'), dict)]
        qrows = complete_pages(qpages)
        if qrows:
            for k, v in _atomic_quality_facts(qrows, lang).items():
                if k in catalog:
                    raise ValueError('Duplicate atomic ID')
                catalog[k] = v
    if result['data_origin'] != SYN or 'trend' not in catalog:
        return catalog, populations
    pages = [e['data'] for e in result['evidence']
             if e['tool'] == TOOL and e['status'] == 'OK' and e['data'].get('selection', 'MONITORING_HISTORY') == 'MONITORING_HISTORY']
    rows = _history(pages)
    if not rows:
        return catalog, populations
    label = task_wrist(pages[0], lang)
    del catalog['trend']
    def add(key, text):
        if key in catalog: raise ValueError('Duplicate atomic ID')
        catalog[key] = {'text': label + ': ' + text, 'source_tool': TOOL}
    def L(tr, en): return tr if lang == 'tr' else en
    for lo, hi, text in _groups(rows, lang):
        add(f'trend_{lo}_{hi}', f'{lo if lo == hi else str(lo) + "–" + str(hi)}: {text}.')
    add('monitoring_count', L(f'{len(rows)} monitoring oturumu.', f'{len(rows)} monitoring sessions.'))
    count = sum(r['status'] == 'PERSONAL_DEVIATION_INCREASED' for r in rows)
    add('increased_count', L(f'Artış yönlü sapma görülen oturum sayısı: {count}.', f'Sessions with increased deviation: {count}.'))
    latest = rows[-1]; i = latest['session_index']
    add('latest_monitoring', L(f'Son monitoring kaydı {i}. oturum: ', f'Latest monitoring record: session {i}: ') + _line(latest, lang) + '.')
    eligible = [r for r in rows if r['motion_comparison_eligible'] is True and (r.get('comparison') or {}).get('feature_scores')]
    if eligible:
        i = eligible[-1]['session_index']; add('latest_eligible', L(f'Son geçerli hareket karşılaştırması: {i}. oturum.', f'Latest eligible motion comparison: session {i}.'))
    eps = _episodes(pages[0], rows)
    if eps is None:
        add('episode_incomplete', L('Episode listesi eksik.', 'Episode list is incomplete.'))
    elif not eps:
        add('episode_none', L('Doğrulanmış sapma episode kaydı yok.', 'No confirmed deviation episode recorded.'))
    else:
        for eid, a, b, c, reason in eps:
            add(f'{eid}_confirmation', L(f'{eid}: ilk sapma {a}. oturumda; sürekli sapma {b}. oturumda doğrulandı.', f'{eid}: first deviation at session {a}; persistent deviation confirmed at session {b}.'))
            if c is not None:
                add(f'{eid}_closure', L(f'{eid}: episode {c}. oturumda kapandı. Referansa dönüş klinik iyileşme değildir.', f'{eid}: episode closed at session {c}. Return to reference is not clinical recovery.'))
    return catalog, populations


def build_atomic_catalog(result, lang='tr'):
    return build_atomic_catalog_with_populations(result, lang)[0]


def read_history(reader):
    if reader.origin!=SYN: raise ValueError('Synthetic scope required')
    pages=[]; offset=0
    while True:
        ev=reader.call(TOOL,{'limit':30,'offset':offset})
        if (ev['tool']!=TOOL or ev['clinical_interpretation_allowed'] is not False or (ev['subject_id'],ev['data_origin'],ev['reference_id'])!=(reader.subject,SYN,reader.ref)):
            raise ValueError('Evidence scope mismatch')
        if ev['status']!='OK': return None,None
        p=ev['data']; total=integer(p['total'])
        if total>240 or p['offset']!=offset: return None,None
        pages.append(p); nxt=p['next_offset']
        if nxt is None: break
        if type(nxt) is not int or nxt!=offset+len(p['items']) or not offset<nxt<total: raise ValueError('Pagination mismatch')
        offset=nxt
    return pages[0],_history(pages)


def direct_refinement(reader,intent,bounds):
    def wrap(body):
        return render({'direct':{'text':body,'source_tool':TOOL}},['direct'],SYN,'tr')
    if intent=='TREND_RANGE':
        lo,hi=bounds
        if not 1<=lo<=hi<=100000 or hi-lo+1>MAX_RANGE:
            return 'Lütfen artan sırada, en fazla 30 oturum içeren geçerli bir aralık sor.'
    page,rows=read_history(reader)
    if not rows: return wrap('Monitoring geçmişi mevcut değil veya eksik; kesin bir sonuç verilemez.')
    label=task_wrist(page,'tr')
    if intent=='TREND_RANGE':
        chosen=[r for r in rows if lo<=r['session_index']<=hi]
        lines=[f'{label} — {lo}–{hi}. oturum aralığı (monitoring):']
        for a,b,text in _groups(chosen): lines.append(f'{a if a==b else str(a)+"–"+str(b)}: {text}.')
        missing=sorted(set(range(lo,hi+1))-{r['session_index'] for r in chosen})
        if missing: lines.append('Monitoring verisi bulunmayan oturumlar: '+', '.join(map(str,missing))+'.')
        lines.append('Referansa dönüş klinik iyileşme, artan sapma hastalık ilerlemesi değildir.')
        return wrap('\n'.join(lines))
    if intent=='LATEST_ELIGIBLE':
        eligible=[r for r in rows if r['motion_comparison_eligible'] is True and (r.get('comparison') or {}).get('feature_scores')]
        if not eligible:
            return wrap(label+': geçerli hareket karşılaştırması bulunamadı.')
        last=eligible[-1]['session_index']
        return wrap(f'{label}: Son geçerli hareket karşılaştırması {last}. oturumda yapıldı.')
    if intent=='EPISODE_CONFIRMATION':
        eps=_episodes(page,rows)
        if eps is None: return wrap('Episode listesi eksik; doğrulama zamanı güvenle belirlenemiyor.')
        if not eps: return wrap('Doğrulanmış sapma episode kaydı yok.')
        return wrap(label+':\n'+'\n'.join(f'{eid}: ilk sapma {a}. oturumda; sürekli sapma {b}. oturumda doğrulandı.' for eid,a,b,_,_ in eps))
    raise ValueError('Unknown refinement intent')
