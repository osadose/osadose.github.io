OSE OSADOLOR — DATA & AI PORTFOLIO

This repository contains the static portfolio website published at
https://osadose.github.io/. It is built with HTML, CSS, and a small vanilla
JavaScript enhancement. There is no build step, package manager, or external
runtime library; all project content remains visible without JavaScript.

LOCAL PREVIEW

From the repository root, run:

    python3 -m http.server 8000

Then open http://localhost:8000/.

SITE CONTENT

- index.html contains the homepage project carousel and contact links.
- portfolio.html contains a filterable project gallery.
- assets/css/portfolio.css contains the site's responsive styles.
- assets/css/gallery.css gives the homepage a responsive menu overlay and
  an open-book project carousel with two facing pages per desktop spread.
- assets/js/portfolio.js powers the menu, project carousel, and word-cue filters.
- images/ contains the images used by the site.
- Homepage project visuals are saved notebook results or source-dataset
  samples. The CIFAR-10 tiles come from the official sample gallery at
  https://www.cs.toronto.edu/~kriz/cifar.html; they are dataset examples,
  not classifier predictions.
- projects/ contains individual case-study pages for three featured notebooks.
- MHP.ipynb is an exploratory analysis of mental-health indicators in the
  2022 US Behavioral Risk Factor Surveillance System (BRFSS) survey. It
  compares classification approaches and class-balancing methods. It is an
  educational project, not a clinical or diagnostic tool.
- Additional notebook links point to the author's osadose GitHub repository.
- Featured case studies report notebook outputs with methodology caveats;
  reported notebook metrics have not been independently reproduced.

NOTEBOOK DATA

The MHP notebook expects the BRFSS 2022 LLCP2022.XPT survey file to be
available in Google Drive at the path specified in the notebook. The dataset
is not included in this repository. Review the data source's terms and the
notebook's preprocessing, evaluation, and limitations before reusing results.

PUBLISHING

GitHub Pages can publish the repository root from the main branch. The site
does not require a separate build or deployment command.
