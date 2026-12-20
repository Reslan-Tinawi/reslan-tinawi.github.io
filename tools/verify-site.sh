#!/usr/bin/env bash
set -euo pipefail

site_dir="${1:-_site}"

fail() {
  echo "::error::$*" >&2
  exit 1
}

assert_file() {
  [[ -f "$site_dir/$1" ]] || fail "Missing generated file: $1"
}

assert_contains() {
  local file="$1"
  local needle="$2"
  grep -qF -- "$needle" "$site_dir/$file" || fail "$file does not contain: $needle"
}

count_occurrences() {
  local needle="$1"
  { grep -RhoF --include='*.html' -e "$needle" "$site_dir" 2>/dev/null || true; } | wc -l | tr -d ' '
}

count_files() {
  local needle="$1"
  { grep -RlF --include='*.html' -e "$needle" "$site_dir" 2>/dev/null || true; } | wc -l | tr -d ' '
}

assert_equal() {
  local expected="$1"
  local actual="$2"
  local description="$3"
  [[ "$actual" == "$expected" ]] || fail "$description: expected $expected, found $actual"
}

[[ -d "$site_dir" ]] || fail "Site directory does not exist: $site_dir"

for file in \
  index.html \
  about/index.html \
  categories/index.html \
  tags/index.html \
  archives/index.html \
  404.html \
  feed.xml \
  robots.txt \
  sitemap.xml \
  CNAME \
  assets/css/jekyll-theme-chirpy.css \
  assets/js/dist/theme.min.js \
  assets/js/data/search.json \
  assets/js/plotly-loader.js \
  categories/machine-learning/index.html \
  categories/nlp/index.html \
  categories/data-visualization/index.html \
  categories/data-science/index.html \
  tags/nlp/index.html \
  tags/plotly/index.html
do
  assert_file "$file"
done

assert_contains CNAME 'reslan-tinawi.co.uk'
assert_contains index.html 'https://reslan-tinawi.co.uk'
assert_contains index.html 'id="search-trigger"'
assert_contains index.html 'id="search-results"'
assert_contains index.html 'id="mode-toggle"'
assert_contains index.html 'data-theme-mode="light"'
assert_contains index.html 'data-theme-mode="dark"'
assert_contains index.html 'data-theme-mode="system"'

posts=(
  2020/05/26/text-classification-using-sklearn-and-nltk.html
  2020/06/06/covid-19-visualization.html
  2021/10/30/graduate-admission-exploratory-data-analysis.html
)

for post in "${posts[@]}"; do
  assert_file "$post"
  assert_contains "$post" 'assets/js/plotly-loader.js'
  assert_contains "$post" 'id="mode-toggle"'
  if grep -qF 'assets/js/toc.js' "$site_dir/$post"; then
    fail "$post still loads the Minimal Mistakes TOC script"
  fi
done

assert_contains 2020/06/06/covid-19-visualization.html 'mathjax@4/tex-mml-chtml.js'
assert_contains 2020/06/06/covid-19-visualization.html 'Fatality'
assert_equal 1 "$(count_files 'mathjax@4/tex-mml-chtml.js')" 'MathJax 4 page count'
assert_equal 1 "$(count_files 'assets/css/lime.css')" 'LIME stylesheet page count'
assert_equal 2 "$(count_files 'assets/css/plotly.css')" 'Plotly stylesheet page count'
assert_equal 3 "$(count_files 'assets/js/plotly-loader.js')" 'Plotly loader page count'
assert_equal 52 "$(count_occurrences 'window.plotlyCharts.push')" 'Plotly chart registration count'
assert_equal 52 "$(count_occurrences 'window.reslanPlotlyRender(')" 'Plotly render call count'
assert_equal 2 "$(count_occurrences 'Plotly.addFrames')" 'Plotly animation frame count'
assert_equal 4 "$(count_occurrences '<li><%- user %></li>')" 'Raw LIME template string count'

if grep -RqsF --include='*.html' \
  -e 'UA-167142401-1' \
  -e 'googletagmanager.com' \
  -e 'google-analytics.com' \
  "$site_dir"; then
  fail 'Unexpected analytics code remains in generated HTML'
fi

if grep -RqsF --include='*.html' \
  -e 'search__toggle' \
  -e 'assets/js/toc.js' \
  -e 'cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5' \
  -e 'plotly-latest.min.js' \
  -e 'https://reslan-tinawi.github.io' \
  "$site_dir"; then
  fail 'Legacy Minimal Mistakes output remains in generated HTML'
fi

if grep -RqsF --include='*.css' \
  -e 'minimal-mistakes' \
  -e 'article.page{float:left' \
  "$site_dir/assets/css"; then
  fail 'Legacy Minimal Mistakes CSS remains in generated CSS'
fi

echo "Generated-site verification passed for $site_dir"
