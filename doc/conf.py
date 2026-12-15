import os

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.autodoc",
    "sphinxcontrib.autodoc_pydantic",
    "autoapi.extension",
    "sphinx.ext.viewcode",
]

project = "PolarWind"
copyright = "2026, MeteoSwiss"
author = "Simone Balmelli"

version = os.getenv("VERSION", default="")
build_id = os.getenv("BUILD_ID", default="")
release = f"{version}-{build_id}"

exclude_patterns = ["_build"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# html template settings
html_title = project
html_theme = "pydata_sphinx_theme"

html_last_updated_fmt = "%d.%m.%Y"

html_theme_options = {
    "show_nav_level": 2,
    "navigation_depth": 4,
    "show_toc_level": 1,
    "secondary_sidebar_items": ["page-toc"],
    "logo": {
        "text": project,
        "image_light": "_static/app-icon_meteoswiss_rounded_rgb.png",
        "image_dark": "_static/app-icon_meteoswiss_rounded_rgb.png",
    },
    "switcher": {
        "json_url": os.getenv("VERSION_SWITCHER_CONFIG_URL", "_static/switcher_config.json"),
        "version_match": os.getenv("VERSION", "dev")
    },
    "navbar_end": ["navbar-icon-links", "theme-switcher", "version-switcher"],
    "footer_start": ["version", "last-updated", "copyright"],
    "footer_end": ["theme-version", "sphinx-version"]
}

# Disable left side navigation of specific pages, since they are empty
# (BUG in theme: https://github.com/pydata/pydata-sphinx-theme/issues/1662)
html_sidebars = {"usage": [], "changelog": [], "migration_guide": [], "readme": []}

html_static_path = ["_static"]

napoleon_use_param = False  # improve parameters description
add_module_names = False  # avoid the display of redundant module names

autoapi_dirs = ["../polarwind"]
autoapi_options = ["members", "undoc-members", "show-inheritance", "show-module-summary", "imported-members"]
# polarwind.config is documented separately via autodoc_pydantic in config.rst, since
# autoapi's static AST-based parser cannot evaluate pydantic Field(...) defaults/constraints.
autoapi_ignore = ["*/config/*"]
# expected: other modules reference types from the excluded polarwind.config package
suppress_warnings = ["autoapi.python_import_resolution"]

autodoc_pydantic_model_show_json = False
autodoc_pydantic_field_show_default = True
