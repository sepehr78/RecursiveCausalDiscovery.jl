using Documenter
using RecursiveCausalDiscovery

# the examples and the Julia code in the README have to run, too
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
code_blocks = [only(m) for m in eachmatch(r"```julia\n(.*?)```"s, readme)]
cd(joinpath(@__DIR__, "..", "examples")) do
    code = join(filter(!contains("]add"), code_blocks), "\n")
    include_string(Module(), code, "README.md")
    foreach(file -> Base.include(Module(), abspath(file)), filter(endswith(".jl"), readdir()))
end

DocMeta.setdocmeta!(RecursiveCausalDiscovery, :DocTestSetup,
    :(using RecursiveCausalDiscovery); recursive = true)

makedocs(;
    modules = [RecursiveCausalDiscovery],
    sitename = "RecursiveCausalDiscovery.jl",
    pages = ["Home" => "index.md", "Guide" => "guide.md", "Reference" => "reference.md"],
    format = Documenter.HTML(; edit_link = "main"),
    checkdocs = :exports
)

# there is one version of the documentation, the one of the main branch
deploydocs(;
    repo = "github.com/sepehr78/RecursiveCausalDiscovery.jl.git",
    devbranch = "main",
    versions = nothing
)
