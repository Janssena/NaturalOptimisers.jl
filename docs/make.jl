using Documenter
using NaturalOptimisers
using Optimisers

DocMeta.setdocmeta!(NaturalOptimisers, :DocTestSetup, :(using NaturalOptimisers); recursive=true)

makedocs(;
    modules = [NaturalOptimisers],
    sitename = "NaturalOptimisers.jl",
    authors = "Janssena",
    format = Documenter.HTML(;
        canonical = "https://janssena.github.io/NaturalOptimisers.jl",
        edit_link = "main",
        assets = ["assets/custom.css"],
        prettyurls = get(ENV, "CI", "false") == "true",
    ),
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "Training" => "guide/training.md",
            "Objective and posterior" => "guide/posterior.md",
        ],
        "Optimisers" => [
            "NaturalDescent" => "optimisers/natural_descent.md",
            "IVON" => "optimisers/ivon.md",
            "EVON" => "optimisers/evon.md",
        ],
        "API reference" => "api.md",
    ],
)

deploydocs(;
    repo = "github.com/Janssena/NaturalOptimisers.jl.git",
    devbranch = "main",
    push_preview = true,
)
