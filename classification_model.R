library(tidyverse) # loading in necessary libraries
library(tidymodels)
library(readr)

train <- read_csv("train_class.csv") # read in csv file 
train <- train |> 
  select(-name) # enables us to predict winner perfectly 
test <- read_csv("test_class.csv")

set.seed(101) # ensures reproducibility 

rec2 <- recipe(winner ~ ., data = train) |> 
  step_mutate(winner = factor(winner), skip = TRUE) |> # implement skip = TRUE, apply mutate only during training
  step_mutate(
    x2013_code = factor(x2013_code, levels = as.character(1:6), ordered = TRUE), # applies factor to urban/rural code, ensures rf can use this as ordinal variable
    # rural areas more likely to vote for Trump and urban areas more likely for Biden
    skip = FALSE # set to false, because both training and test data have rural/urban code
  ) |>
  update_role(id, new_role = "id_variable") |> # using VIP for simplest rf model, id ranks high. Make sure this is not used for modeling. We will later remove this predictor
  step_indicate_na(starts_with("income_per_cap_"), starts_with("gdp_")) |> # lets the model know if these variables have NA values 
  step_impute_median(starts_with("income_per_cap_"), starts_with("gdp_")) |> # replaces the NA values with the median of the column 
  step_mutate(across(x0002e:x0089e, ~ ifelse(x0001e > 0, .x / x0001e, NA_real_),  # transforms each of the raw populations 
                     # into proportions, proportions are more useful for our rf model 
                     .names = "pct_{col}")) |> 
  step_rm(x0002e:x0089e) |> # drop the original raw count columns, since we used them to calculate our proportions, this step will be repeated with respect to new calculations of proportions 
  step_mutate( # want to calculate the proportion of 18-24 yr olds, within each bin of education level
    c01_002_prop = ifelse(c01_001e > 0, c01_002e / c01_001e, NA),
    c01_003_prop = ifelse(c01_001e > 0, c01_003e / c01_001e, NA),
    c01_004_prop = ifelse(c01_001e > 0, c01_004e / c01_001e, NA),
    c01_005_prop = ifelse(c01_001e > 0, c01_005e / c01_001e, NA)) |> 
  step_rm(c01_002e, c01_003e, c01_004e, c01_005e) |> # drop original raw count columns
  step_mutate( # calculate the proportion of 25+ yr olds within each bin of education level
    c01_007_prop = ifelse(c01_006e > 0, c01_007e / c01_006e, NA),
    c01_008_prop = ifelse(c01_006e > 0, c01_008e / c01_006e, NA),
    c01_009_prop = ifelse(c01_006e > 0, c01_009e / c01_006e, NA),
    c01_010_prop = ifelse(c01_006e > 0, c01_010e / c01_006e, NA),
    c01_011_prop = ifelse(c01_006e > 0, c01_011e / c01_006e, NA),
    c01_012_prop = ifelse(c01_006e > 0, c01_012e / c01_006e, NA),
    c01_013_prop = ifelse(c01_006e > 0, c01_013e / c01_006e, NA),
    c01_014_prop = ifelse(c01_006e > 0, c01_014e / c01_006e, NA),
    c01_015_prop = ifelse(c01_006e > 0, c01_015e / c01_006e, NA)) |>
  step_rm(c01_007e, c01_008e, c01_009e, c01_010e, c01_011e, c01_012e, c01_013e, c01_014e, c01_015e ) |> # drop original raw count columns
  step_mutate( # calculate the proportion of 25-34 yr olds within each bin of education level
    c01_017_prop = ifelse(c01_016e > 0, c01_017e / c01_016e, NA),
    c01_018_prop = ifelse(c01_016e > 0, c01_018e / c01_016e, NA)) |> 
  step_rm(c01_017e, c01_018e) |> # drop original raw count columns 
  step_mutate( # calculate the proportion of 35-44 yr olds within each bin of education level 
    c01_020_prop = ifelse(c01_019e > 0, c01_020e / c01_019e, NA),
    c01_021_prop = ifelse(c01_019e > 0, c01_021e / c01_019e, NA)) |> 
  step_rm(c01_020e, c01_021e) |> # drop original raw count columns
  step_mutate( # calculate the proportion of 45–64 yr olds within each bin of education level
    c01_023_prop = ifelse(c01_022e > 0, c01_023e / c01_022e, NA),
    c01_024_prop = ifelse(c01_022e > 0, c01_024e / c01_022e, NA)) |> 
  step_rm(c01_023e, c01_024e) |> # drop original raw count columns 
  step_mutate( # calculate the proportion of 65+ yr olds within each bin of education level 
    c01_026_prop = ifelse(c01_025e > 0, c01_026e / c01_025e, NA),
    c01_027_prop = ifelse(c01_025e > 0, c01_027e / c01_025e, NA)) |> 
  step_rm(c01_026e, c01_027e) |> # drop original raw count columns 
  step_mutate( # want to calculate the growth in gdp and income. gdp and income are skewed for counties, so we log transform 
    gdp_growth_log = log1p(gdp_2020) - log1p(gdp_2016),
    income_growth_log = log1p(income_per_cap_2020) - log1p(income_per_cap_2016)) |> 
  step_rm(gdp_2016, gdp_2017, gdp_2018, gdp_2019,
          income_per_cap_2016, income_per_cap_2017, income_per_cap_2018, income_per_cap_2019) |> # drop older years 
  step_log(total_votes, gdp_2020, income_per_cap_2020, offset = 1) |> # since we want to stabilize scaling, apply log(x+1)
  step_nzv(all_predictors()) |> # removes near zero variance predictors 
  step_rm(has_role("id_variable")) # remove id

set.seed(101) # ensures reproducibility
folds <- vfold_cv(train, v = 5, strata = winner) # 5-fold CV, stratified on winner 

rf_mod <- rand_forest( # random forest model, tuning mtry and min_n, with 1000 trees
  mtry = tune(),
  min_n = tune(),
  trees = 1000) |>
  set_engine("ranger", importance = "impurity") |> 
  set_mode("classification") # classification random forest

rf_wflow <- workflow() |>  # defining rf workflow
  add_recipe(rec2) |>
  add_model(rf_mod)

p <- rec2 |> # after preprocessing, we want to count the number of predictors in our rf model
  prep() |>
  bake(new_data = NULL) |> # processes training data 
  select(-winner) |>
  ncol()

mtry_lower <- max(1L, floor(sqrt(p) / 2)) # defining range for mtry parameters
mtry_upper <- min(p, 2L * ceiling(sqrt(p)))

rf_params <- parameters( 
  finalize(mtry(), tibble(.preds = rep(NA, p))),  # finalizes max number of predictor columns of mtry, and min_n
  min_n()) |> 
  update( # refines the range for mtry and min_n 
    mtry = mtry(c(mtry_lower, mtry_upper)), 
    min_n = min_n(c(2L, 50L)))

rf_grid <- grid_random(rf_params, size = 20) # initializes set of hyper parameter combinations to test

rf_metrics <- metric_set(roc_auc, accuracy, bal_accuracy) # defines what metrics we want to track

rf_tuned <- tune_grid( # Will begin to tune our grid hyperparameters using the previously created cv folds
  rf_wflow,
  resamples = folds,
  grid = rf_grid,
  metrics = rf_metrics,
  control = control_grid(verbose = TRUE)) # will print updates of progress

collect_metrics(rf_tuned) |> # summarize and pick best hyperparameters from the tuning results
  arrange(desc(mean)) |>
  print(n = 15)

best_auc <- select_best(rf_tuned, metric = "roc_auc") # select the best performing hyperparameter set, according to AUC
best_auc

rf_final_wflow <- finalize_workflow(rf_wflow, best_auc) # finalize workflow 
rf_final_wflow

rf_final_fit <- fit(rf_final_wflow, data = train) # finalize the best combination of our hyperparameters into the workflow

rf_final_spec <- rand_forest( # final rf model w/ tuned hyperparameters 
  mtry = 17,
  min_n = 6,
  trees = 1000) |> 
  set_engine("ranger", seed = 101) |>
  set_mode("classification")

rf_final_wflow <- workflow() |> # specifies final workflow for our model
  add_recipe(rec2) |>
  add_model(rf_final_spec)

rf_final_fit <- fit(rf_final_wflow, data = train) # fit our finalized workflow object on the initial data split

pred_class <- predict(rf_final_fit, new_data = test, type = "class") # generates class predictions (Biden/Trump) for the test data

submission <- test |> # creating test predictions object and selecting the id column to be binded with the predictions made on the test column
  select(id) |>                                   
  bind_cols(winner = as.character(pred_class$.pred_class))

write_csv(submission, "check_rand_for4.csv")
