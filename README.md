# GEEODE: A Google Earth Engine Implementation of Optimization by Differential Evolution

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18611213.svg)](https://doi.org/10.5281/zenodo.18611213)
![GoogleEarthEngine](https://img.shields.io/badge/google%20earth%20engine-%234285F4?style=for-the-badge&logo=googleearthengine&logoColor=white)
![PyTest Status](https://github.com/uzh-eoas/geeode/workflows/PyTest/badge.svg)

![NDVI Curve Fitting](docs/graphics/ee-chart.gif "curve_fitting")

## 🌍🕰️ Summary 📈📉

Do you commonly use time series data in Google Earth Engine? Are you interested in modelling these time series using mathematical models of arbitrary forms (e.g., linear, exponential, logarithmic, etc.)? If so, consider GEEODE as an option for your task.

With GEEODE you can optimize any arbitrary closed-formed algebraic model (expressible via GEE syntax) on a time series image collection using a process called differential evolution. Various options exist to fine-tune the analysis, and accompanying statistics measuring the degree of optimization (i.e., convergence to a final model) can also be produced.

[Here's](https://uzh-eoas.github.io/geeode/) the documentation.

For questions please contact: [Devin Routh](mailto:devin.routh@uzh.ch?subject=GEEODE%20Request) and/or [Claudia Röösli](mailto:claudia.roeoesli@geo.uzh.ch?subject=GEEODE%20Request)

### Repo Description

- `geeode.js`: the Google Earth Engine Code Editor functions; also importable via `require('users/uzheoas/geeode:geeode.js')`
- `src`: the Python implementation of the functions
- `paper`: the directory containing all of the materials for the manuscript
    - `figure_generation.py` creates the images within `docs/graphics`
    - `paper.tex` is the LateX paper file
    - `paper.bib` is the corresponding BibLateX bibliography file
    - `jors.cls` specifies the paper's formatting
    - `main_figure.png` is the principal figure in the paper
    - `paper.pdf` is the outputted paper PDF from `pdflatex`
- `docs`: the directory containing documentation files
- `README.md`: the document you're reading
- `requirements.txt`: a minimal description of the core GEEODE dependencies
- `requirements-tests.txt`: the packages required to run PyTests
- `requirements-docs.txt`: the packages required to serve the documentation
- `LICENSE`: GEEODE's license file
- `pyproject.toml`: GEEODE's Python configuration file

## Installation

### Javascript

Using `geeode` from the [Google Earth Engine Javascript Playground](https://developers.google.com/earth-engine/guides/playground) is as simple as adding the following line to your script of interest:

```javascript
var geeode = require('users/uzheoas/geeode:geeode.js')
```

This functionality makes use of Earth Engine's [script module](https://developers.google.com/earth-engine/guides/playground#script_modules) system.

### Python

To make use of GEEODE's workflow functionality via Python, you can install the module from PyPI via:

```bash
pip install geeode
```

Alternatively, you can install the latest development version from source via:

```bash
git clone https://github.com/uzh-eoas/geeode.git
cd geeode
pip install -e .
```

## Tests

GEEODE is equipped with a PyTest framework for affirming algorithmic fidelity. The tests are designed to run locally using existing GEE credentials or via an access token. To run the tests:

```bash
git clone https://github.com/uzh-eoas/geeode.git
cd geeode
pip install -e ".[test]"
EE_PROJECT='<PROJECTNAME>' GEEODE_TEST_ASSET_ROOT='projects/<PROJECTNAME>/assets' pytest --cov --capture=no
```

When executing the tests, make sure to update `<PROJECTNAME>` with your project's name for both the `EE_PROJECT` and `GEEODE_TEST_ASSET_ROOT` variables (potentially supplying a username instead of a project name within the `GEEODE_TEST_ASSET_ROOT` variable, if the asset root belongs to a different project or user account). Setting `GEEODE_TEST_ASSET_ROOT='projects/<PROJECTNAME>/assets'` ensures the test assets are placed in the proper location for the tests; `EE_PROJECT` is the name of the Google Earth Engine project account you'll use to run the test (which should match the account you have locally authenticated).

For CI or headless environments where you may need to eschew local credentials and authentication, you can instead supply an `EARTHENGINE_TOKEN` variable (a JSON with the `client_id`, `client_secret`, `refresh_token`, and `project` keys).

- Use the `--capture=no` flag to watch the progress via the test's printed statements

To ensure an efficient runtime duration, by default the testing suite randomly selects a functional family group based on a random seed; you can optionally set `GEEODE_TEST_EXPRESSIONS` (an environmental variable) to `ALL` (i.e., `GEEODE_TEST_EXPRESSIONS='ALL'`) when running the tests to select the complete set of functional family groups. Please note: this will launch many tasks and will take considerable time.

If you encounter local credentials issues, consider re-authenticating via Python with `import ee; ee.Authenticate()` or via the [GEE command line tool](https://developers.google.com/earth-engine/guides/command_line#authenticate) using `earthengine authenticate`.

### Cleaning Up Test Assets

The PyTest creates Earth Engine assets in a folder titled `geeode-pytest-results` created within the path you supply as `GEEODE_TEST_ASSET_ROOT`. While keeping these assets speeds up subsequent test runs (given the assets are reused rather than recomputed), you may wish to remove them periodically to reclaim quota space or to force a fully clean test run.

To delete all test assets, run the following from a Python session (or script) after authenticating with the account you used for testing (and after updating the `<PROJECTNAME>` information within `asset_root`):

```python
import ee
# Provide the project string 
ee.Initialize(project='<PROJECTNAME>')

# Set this to the same value you used for GEEODE_TEST_ASSET_ROOT
# Note: cloud projects must include the `/assets` ending
asset_root = 'projects/<PROJECTNAME>/assets'
folder = f'{asset_root}/geeode-pytest-results'

# Delete all assets in the test results folder, then the folder itself
for asset in ee.data.listAssets({'parent': folder})['assets']:
    ee.data.deleteAsset(asset['name'])
    print(f'Deleted: {asset["name"]}')

ee.data.deleteAsset(folder)
print(f'Deleted folder: {folder}')
```

Alternatively, you can run `earthengine rm -r projects/<PROJECTNAME>/assets/geeode-pytest-results` using the [GEE command line tool](https://developers.google.com/earth-engine/guides/command_line#rm).