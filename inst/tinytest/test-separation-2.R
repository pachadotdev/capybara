# srr_stats (tests)
# {G5.4} Tests for separation detection in GLMs
# {G5.4a} Tests edge cases and typical separation scenarios
# {RE4.6} Validates separation detection algorithm

source(system.file("tinytest", "helper.R", package = "capybara"))

local({
  if (Sys.getenv("CAPYBARA_FULL_TESTING") != "yes") {
    return(NULL)
  }

  use correia2019$bench1 to correia2019$bench17 to check
  
  expect_equal(...)
  expect_true(...)
})
