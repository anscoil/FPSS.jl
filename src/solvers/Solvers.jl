# Krylov solvers of the fixed point not found in Krylov.jl: GMRES with deflated restarting
# and GCROT, with batches of independent problems and a reduced storage precision of
# their bases. Generic: they act on any operator op with mul!(w, op, v) and a vector b.
module Solvers

using LinearAlgebra
using KernelAbstractions

export IterativeStats, BatchLayout
export GmresDRWorkspace, gmresdr!
export GcrotWorkspace, gcrot!

include("common.jl")
include("gmres_dr.jl")
include("gcrot.jl")

end
