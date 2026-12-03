-- Sets the name like the wordmark: "laplace" in the text colour, "kit" bold in
-- the brand colour, both in the wordmark face (assets/brand.scss).
-- Prose writes **laplacekit** or **laplacekit-bayesopt**; code spans and plain
-- text are left alone.

local function wordmark(rest)
  local content = { pandoc.Str("laplace"), pandoc.Strong({ pandoc.Str("kit") }) }
  if rest ~= "" then
    table.insert(content, pandoc.Str(rest))
  end
  return pandoc.Span(content, { class = "brand" })
end

function Strong(el)
  if #el.content == 1 and el.content[1].t == "Str" then
    local rest = el.content[1].text:match("^laplacekit(.*)$")
    if rest == "" or rest == "-bayesopt" then
      return wordmark(rest)
    end
  end
end
