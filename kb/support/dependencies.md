# Vendored Static Assets

The vendored C headers that used to live under a top-level `dependencies` directory (OpenCL and
CUDA, with mismatched GPLv3 licence files) were removed in the pre-release packaging cleanup;
nothing built from them.

## Component Inventory

- `gh-pages/static/**`: vendored browser assets for legacy Jupyter/IOCaml pages, including jQuery, jQuery UI, Bootstrap, RequireJS, CodeMirror, highlight.js, marked, notebook JS, CSS, images, and Font Awesome font.
- `gh-pages/pres_resources/**`, `gh-pages/docs/talks/**`, image/PDF/font/binary files: static archival assets.

## Per-File Purpose

- `gh-pages/static/components/*`: vendored JS/CSS libraries used by legacy notebook UI.
- `gh-pages/static/notebook/*`, `gh-pages/static/tree/*`, `gh-pages/static/base/*`: vendored/static notebook frontend code.
- `gh-pages/static/custom/*`, `gh-pages/static/dateformat/*`, `gh-pages/static/auth/js/loginwidget.js`: legacy custom/static helpers.
- Binary/static media under `gh-pages/pres_resources`, `gh-pages/docs/talks`, `gh-pages/docs/lena.png`, `gh-pages/benchmarks/descriptions/images`, and `gh-pages/static/**/images`: static assets; no semantic code review performed.

## Features and APIs

- Static browser assets support legacy notebook browsing/editing/presentation pages and old site UI.

## Invariants

- Static/vendor assets should be treated as third-party unless explicitly owned by this project.

## Potential Invariant Violations or Bugs

- Some vendored static libraries are minified or old (`gh-pages/static/components/jquery/jquery.min.js`, `gh-pages/static/components/jquery-ui/ui/minified/jquery-ui.min.js`, `gh-pages/javascripts/screenfull.min.js`); they were inventoried as vendor/static, not line-by-line audited.

## Performance and Maintainability Risks

- Old static JS/CSS libraries increase security-maintenance burden if active pages load them.
- Binary assets and one-line vendored/minified files make code review and provenance tracking difficult.
- Inaccurate license metadata can block package publication or redistribution.

## Related Tests and Checks

- No direct dependency provenance or license validation checks were found.
- Site build implicitly includes static assets through Jekyll.

## Missing Tests

- Static asset vulnerability/version scan or explicit archived-status policy.
- Checksum verification for vendored third-party files.

## Concrete Improvement Candidates

- Add a static/vendor manifest for `gh-pages/static/**` and mark inactive legacy notebook assets as archived.
- Consider removing unused legacy static libraries from active Jekyll output.
