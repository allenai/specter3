"""pplx-decider-flash-v1.2 (4B), v0 framing (no task prompt, pointwise noul), on the 24 cached_500q sets: the same request bundle as
the 27B column (copied from c500_v0), scored under tag flash12; eval with the margin rule -> pplx-decider-flash-v0-margin__<task>__<V>.json"""
import sys
import c500
sys.path.insert(0, "/root/specterv3_development/scratch/jev")
import decider_eval as de
de.FRAME = "v0"; de.page_jobs = lambda: list(c500.JOBS)
de.evaluate("/weka/aps/specter3/jev_decider/c500_flash_v0", "noul", "flash12-fp32", "pplx-decider-flash-v0",
            "/weka/aps/specter3/jev_decider/models/pplx-decider-flash-v1.2")
