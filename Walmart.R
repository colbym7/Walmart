library(tidyverse)
library(tidymodels)
library(vroom)
library(lubridate)
library(prophet)
library(patchwork)


train <- vroom('C:\\Users\\cjmsp\\Desktop\\Stat348\\Walmart\\train.csv')
test <- vroom('C:\\Users\\cjmsp\\Desktop\\Stat348\\Walmart\\test.csv')
features <- vroom('C:\\Users\\cjmsp\\Desktop\\Stat348\\Walmart\\features.csv')

summary(train$Weekly_Sales)
length(train$Weekly_Sales[train$Weekly_Sales<0])
plot(density(train$Weekly_Sales[train$IsHoliday=='FALSE']), xlim = c(0, 20000))
lines(density(train$Weekly_Sales[train$IsHoliday=='TRUE']))

unique(test$Dept)
unique(train$Dept)

sum(is.na(features$MarkDown5))
summary(features$CPI)

summary(train$MarkDown1)

features <- features %>%
  mutate(across(MarkDown1:MarkDown5, ~ replace_na(., 0))) %>%
  mutate(TotalMarkDown = rowSums(across(MarkDown1:MarkDown5))) %>%
  mutate(MarkdownFlag = ifelse(TotalMarkDown != 0, 1, 0))

feature_recipe <- recipe(~., data=features) %>%
  step_mutate(DecDate = decimal_date(Date)) %>%
  step_impute_bag(CPI, Unemployment,
                  impute_with = imp_vars(DecDate, Store))
imputed_features <- juice(prep(feature_recipe))


train <- left_join(
  train, imputed_features
)

test <- left_join(
  test, imputed_features
)


one_store <- train %>%
  filter(
    Store == 1 & Dept == 1
  )

one_recipe <- recipe(Weekly_Sales ~ ., data = one_store) %>%
  step_date(Date, features='doy') %>%
  step_range(Date_doy, min=0, max=pi) %>%
  step_mutate(sinDOY=sin(Date_doy), cosDOY = cos(Date_doy)) %>%
  step_rm(Date) %>%
  step_mutate_at(all_logical_predictors(), fn = factor) %>%
  step_dummy(all_nominal_predictors())
prepped_recipe <- prep(one_recipe)
baked_data <- bake(prepped_recipe, new_data = NULL)


preg_model <- linear_reg(penalty = tune(),
                         mixture = tune())%>%
  set_engine('glmnet')

preg_wf <- workflow() %>%
  add_recipe(one_recipe) %>%
  add_model(preg_model)

grid_tuning_params <- grid_regular(penalty(),
                                   mixture(),
                                   levels = 5)
folds <- vfold_cv(train, v = 5)

CV_results <- preg_wf %>%
  tune_grid(resamples=folds,
            grid = grid_tuning_params,
            metrics = metric_set(rmse))
CV_results %>% 
  show_best(metric = "rmse", n = 1)


store <- 1
dept <- 1

sd_train <- train %>%
  filter(Store==store, Dept==dept) %>%
  rename(y=Weekly_Sales, ds=Date)
sd_test <- test %>%
  filter(Store == store, Dept==dept) %>%
  rename(ds=Date)

prophet_model <- prophet() %>%
  add_regressor('CPI') %>%
  add_regressor('Unemployment') %>%
  add_regressor('TotalMarkDown') %>%
  fit.prophet(df=sd_train)

fitted_vals <- predict(prophet_model, df=sd_train)
test_preds <- predict(prophet_model, df=sd_test)

plot1 <- ggplot() +
  geom_line(data=sd_train, aes(x=ds, y=y, color ='Data')) +
  geom_line(data=fitted_vals, aes(x=as.Date(ds), y=yhat, color="Fitted")) +
  geom_line(data=test_preds, aes(x=as.Date(ds), y=yhat, color="Forecast")) +
  scale_color_manual(values = c('Data' = "black", "Fitted" = 'blue', "forecast" = 'red')) +
  labs(color='')


store2 <- 7
dept2 <- 7

sd_train2 <- train %>%
  filter(Store==store2, Dept==dept2) %>%
  rename(y=Weekly_Sales, ds=Date)
sd_test2 <- test %>%
  filter(Store == store2, Dept==dept2) %>%
  rename(ds=Date)

prophet_model2 <- prophet() %>%
  add_regressor('CPI') %>%
  add_regressor('Unemployment') %>%
  add_regressor('TotalMarkDown') %>%
  fit.prophet(df=sd_train2)

fitted_vals2 <- predict(prophet_model2, df=sd_train2)
test_preds2 <- predict(prophet_model2, df=sd_test2)

plot2 <- ggplot() +
  geom_line(data=sd_train2, aes(x=ds, y=y, color ='Data')) +
  geom_line(data=fitted_vals2, aes(x=as.Date(ds), y=yhat, color="Fitted")) +
  geom_line(data=test_preds2, aes(x=as.Date(ds), y=yhat, color="Forecast")) +
  scale_color_manual(values = c('Data' = "black", "Fitted" = 'blue', "forecast" = 'red')) +
  labs(color='')

plot1 + plot2




features <- features %>%
  mutate(across(starts_with("MarkDown"), ~ replace_na(., 0))) %>%
  mutate(across(starts_with("MarkDown"), ~ pmax(., 0))) %>%
  mutate(
    MarkDown_Total = rowSums(across(starts_with("MarkDown")), na.rm = TRUE),
    MarkDown_Flag = if_else(MarkDown_Total > 0, 1, 0),
    MarkDown_Log   = log1p(MarkDown_Total)
  ) %>%
  select(-MarkDown1, -MarkDown2, -MarkDown3, -MarkDown4, -MarkDown5)

## Impute Missing CPI and Unemployment
feature_recipe <- recipe(~., data=features) %>%
  step_mutate(DecDate = decimal_date(Date)) %>%
  step_impute_bag(CPI, Unemployment,
                  impute_with = imp_vars(DecDate, Store))
imputed_features <- juice(prep(feature_recipe))

########################
## Merge the Datasets ##
########################

fullTrain <- left_join(train, imputed_features, by=c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday=IsHoliday.x) %>%
  select(-MarkDown_Total)
fullTest <- left_join(test, imputed_features, by=c("Store", "Date")) %>%
  select(-IsHoliday.y) %>%
  rename(IsHoliday=IsHoliday.x) %>%
  select(-MarkDown_Total)
plot_missing(fullTrain)
plot_missing(fullTest)

##################################
## Loop Through the Store-depts ## 
## and generate predictions.    ##
##################################
all_preds <- tibble(Id = character(), Weekly_Sales = numeric())
n_storeDepts <- fullTest %>% distinct(Store, Dept) %>% nrow()
cntr <- 0
for(store in unique(fullTest$Store)){
  
  store_train <- fullTrain %>%
    filter(Store==store)
  store_test <- fullTest %>%
    filter(Store==store)
  
  for(dept in unique(store_test$Dept)){
    
    ## Filter Test and Training Data
    dept_train <- store_train %>%
      filter(Dept==dept)
    dept_test <- store_test %>%
      filter(Dept==dept)
    
    ## If Statements for data scenarios
    if(nrow(dept_train)==0){
      ## Predict 0
      preds <- dept_test %>%
        transmute(Id=paste(Store, Dept, Date, sep="_"),
                  Weekly_Sales=0)
      
    } else if(nrow(dept_train) < 10 && nrow(dept_train) > 0){
      
      ## Predict the mean
      preds <- dept_test %>%
        transmute(Id=paste(Store, Dept, Date, sep="_"),
                  Weekly_Sales=mean(dept_train$Weekly_Sales))
      
    } else {
      
      ## Fit a penalized regression model
      my_recipe <- recipe(Weekly_Sales ~ ., data = dept_train) %>%
        step_mutate(Holiday = as.integer(IsHoliday)) %>%
        step_date(Date, features=c("week", "month","year")) %>%
        step_rm(Date, Store, Dept, IsHoliday)
      prepped_recipe <- prep(my_recipe)
      tst <- bake(prepped_recipe, new_data=dept_test)
      
      my_model <- rand_forest(mtry=3,
                              trees=100,
                              min_n=5) %>%
        set_engine("ranger") %>%
        set_mode("regression")
      
      my_wf <- workflow() %>%
        add_recipe(my_recipe) %>%
        add_model(my_model) %>%
        fit(dept_train)
      
      preds <- dept_test %>%
        transmute(Id=paste(Store, Dept, Date, sep="_"),
                  Weekly_Sales=predict(my_wf, new_data = .) %>%
                    pull(.pred))
      
    }
    
    ## Bind predictions together
    all_preds <- bind_rows(all_preds,
                           preds)
    
    ## Print out Progress
    cntr <- cntr+1
    cat("Store", store, "Department", dept, "Completed.",
        round(100 * cntr / n_storeDepts, 1), "% overall complete.\n")
    
  } ## End Dept Loop
  
} ## End Store Loop

## Write out after each store so I don't have to start over
vroom_write(x=all_preds, 
            file=paste0("C://Users//cjmsp//Desktop//Stat348//Walmart//Predictions.csv"), delim=",")
