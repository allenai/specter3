"""Write _roots.txt (pkl name, eval source root, split, fmt, entity_marker_mode) for every eval payload; read by fetch_evalstores.sh."""
import glob, pickle, os
HERE = os.path.dirname(os.path.abspath(__file__))
D4 = "/weka/aps/specter3/devfull4/cache"
fs = sorted(glob.glob('/weka/aps/specter3/devtest_t500/cache/*.pkl')) + [f'{D4}/{x}' for x in [
    'quote_long_context__gpt_sol_6_1_labels_cached_test_500q_long_context.pkl', 's2and_author_disambiguation_v2__test.pkl',
    's2and_author_disambiguation_v2__dev.pkl', 'quote_long_context__gpt_sol_6_1_labels_cached_500q_long_context.pkl',
    'lq_quote__pf_required_criteria_appended_v3_gpt_labels_500q.pkl', 'lq_paper__pf_required_criteria_appended_v3_gpt_labels_500q.pkl']] \
    + sorted(glob.glob(f'{D4}/*__gpt_sol_6_1_labels_cached_500q.pkl'))
with open(f"{HERE}/_roots.txt", "w") as out:
    for f in fs:
        s = pickle.load(open(f, 'rb'))['spec']
        print(f.split('/')[-1], s['root'], s['split'], s['fmt'], s.get('entity_marker_mode'), sep='\t', file=out)
