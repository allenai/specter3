import sys; sys.path.insert(0, "/root/specterv3_development/scratch/testlabels")
import t500v95
from devfull4 import materialize
t = sys.argv[1]; print("OK", t, materialize.build(t, t500v95.V), flush=True)
