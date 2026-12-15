# Literature search for preprint "Light from threads": claims.tsv -> queries (OpenAlex, arXiv, INSPIRE) -> snowball (OpenAlex refs + cited-by) -> ranked candidates per claim.
import csv, json, re, sys, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
OUT = sys.argv[2] if len(sys.argv) > 2 else 'cands.json'
UA = {'User-Agent': 'lit-search-script/0.1'}
def get(url, tries=3):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r: return r.read()
        except Exception as e:
            time.sleep(3 * (t + 1)); err = e
    print('FAIL', url[:120], err, file=sys.stderr); return None
STOP = set('a an the of from in on for and or to with by as at is are be via near u 1 lattice model theory'.split())
def toks(s): return [w for w in re.findall(r'[a-z0-9]+', s.lower()) if w not in STOP and len(w) > 2]
def abstract(inv):
    if not inv: return ''
    pos = sorted((p, w) for w, ps in inv.items() for p in ps); return ' '.join(w for _, w in pos)
def oa_works(params):
    p = dict(params); p['select'] = 'id,doi,display_name,publication_year,cited_by_count,abstract_inverted_index,referenced_works,ids'
    b = get('https://api.openalex.org/works?' + urllib.parse.urlencode(p)); 
    if not b: return []
    out = []
    for w in json.loads(b).get('results', []):
        arx = None
        for loc in (w.get('ids') or {}).values():
            if isinstance(loc, str) and 'arxiv' in loc.lower(): arx = loc
        out.append(dict(key=w['id'], title=w.get('display_name') or '', year=w.get('publication_year'), cites=w.get('cited_by_count', 0),
                        doi=w.get('doi'), abs=abstract(w.get('abstract_inverted_index'))[:1500], refs=w.get('referenced_works', []), src='oa'))
    return out
def arxiv(q, n=20):
    terms = ' AND '.join(f'all:{w}' for w in toks(q)[:6])
    b = get('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'search_query': terms, 'max_results': n, 'sortBy': 'relevance'})); time.sleep(3.1)
    if not b: return []
    ns = {'a': 'http://www.w3.org/2005/Atom'}; out = []
    for e in ET.fromstring(b).findall('a:entry', ns):
        aid = e.find('a:id', ns).text.split('/abs/')[-1]
        out.append(dict(key='arXiv:' + re.sub(r'v\d+$', '', aid), title=' '.join(e.find('a:title', ns).text.split()), year=int(e.find('a:published', ns).text[:4]),
                        cites=None, doi=None, abs=' '.join(e.find('a:summary', ns).text.split())[:1500], refs=[], src='arxiv'))
    return out
def inspire(q, n=20):
    b = get('https://inspirehep.net/api/literature?' + urllib.parse.urlencode({'q': q, 'size': n, 'fields': 'titles,abstracts,arxiv_eprints,citation_count,publication_info,dois,earliest_date'}))
    if not b: return []
    out = []
    for h in json.loads(b)['hits']['hits']:
        m = h['metadata']; ax = (m.get('arxiv_eprints') or [{}])[0].get('value')
        out.append(dict(key=('arXiv:' + ax) if ax else 'inspire:' + str(h['id']), title=m['titles'][0]['title'], year=int((m.get('earliest_date') or '0')[:4] or 0),
                        cites=m.get('citation_count'), doi=((m.get('dois') or [{}])[0].get('value')), abs=((m.get('abstracts') or [{}])[0].get('value') or '')[:1500], refs=[], src='inspire'))
    return out
def score(c, vocab):
    t = set(toks(c['title'])); a = set(toks(c['abs']))
    return 2 * len(t & vocab) + len(a & vocab)
claims = list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
res = {}
for cl in claims:
    qs = [q.strip() for q in cl['queries (| separated)'].split('|')]
    vocab = set(toks(cl['claim'] + ' ' + ' '.join(qs)))
    pool = {}
    def add(lst, tag):
        for c in lst:
            k = c['key']; old = pool.get(k)
            if old: old['via'].add(tag); old['refs'] = old['refs'] or c['refs']; old['abs'] = old['abs'] or c['abs']; continue
            c['via'] = {tag}; pool[k] = c
    for q in qs:
        add(oa_works({'filter': 'title_and_abstract.search:' + q, 'per_page': 25}), 'oa:q')
        add(arxiv(q), 'arxiv:q'); add(inspire(q), 'inspire:q')
    for c in pool.values(): c['s'] = score(c, vocab)
    seeds = [c for c in sorted(pool.values(), key=lambda c: -c['s']) if c['src'] == 'oa'][:5]
    for sd in seeds:
        add(oa_works({'filter': 'cites:' + sd['key'].split('/')[-1], 'per_page': 50, 'sort': 'cited_by_count:desc'}), 'cites-seed')
        refs = [r.split('/')[-1] for r in sd['refs']][:50]
        if refs: add(oa_works({'filter': 'openalex_id:' + '|'.join(refs), 'per_page': 50}), 'ref-of-seed')
    for c in pool.values(): c['s'] = score(c, vocab)
    top = sorted(pool.values(), key=lambda c: (-c['s'], -(c['cites'] or 0)))[:40]
    res[cl['id']] = dict(claim=cl['claim'], queries=qs, n_pool=len(pool), seeds=[s['title'] for s in seeds],
                         top=[dict(key=c['key'], title=c['title'], year=c['year'], cites=c['cites'], doi=c['doi'], s=c['s'], via=sorted(c['via']), abs=c['abs'][:600]) for c in top])
    print(cl['id'], 'pool', len(pool), 'top score', top[0]['s'] if top else None, flush=True)
    json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
