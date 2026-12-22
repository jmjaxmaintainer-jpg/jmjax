# CRAN-policy behaviour of the setup code; pure R, no Python needed.

test_that("under a package check the backend defaults to two CPU devices", {
  old <- Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("_R_CHECK_LIMIT_CORES_")
          else Sys.setenv("_R_CHECK_LIMIT_CORES_" = old), add = TRUE)
  Sys.setenv("_R_CHECK_LIMIT_CORES_" = "TRUE")
  expect_identical(jmjax:::.jmjax_default_devices(), 2L)
  Sys.setenv("_R_CHECK_LIMIT_CORES_" = "false")
  expect_true(jmjax:::.jmjax_default_devices() >= 1L)
})

test_that("the availability probe leaves the environment as it found it", {
  old <- Sys.getenv("RETICULATE_USE_MANAGED_VENV", unset = NA)
  jmjax:::.jmjax_probe_python()
  expect_identical(Sys.getenv("RETICULATE_USE_MANAGED_VENV", unset = NA), old)
})

test_that("a fit does not touch the user's options()", {
  expect_null(getOption("jmjax.compiled_shapes"))
})

test_that("jmjax_setup() asks for a supported Python", {
  expect_identical(jmjax:::.jmjax_python_versions, ">=3.9,<3.13")
  expect_true(all(c("jax==0.4.30", "jaxlib==0.4.30", "numpyro==0.15.0") %in%
                    jmjax:::.jmjax_core_pins))
})
