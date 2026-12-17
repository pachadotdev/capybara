library(capybara)

correia2019 = capybara::correia2019

# read.csv("dev/separation_datasets/01.csv")

finp <- list.files("dev/separation_datasets", full.names = T)

for (i in seq_along(finp)) {
    x = paste0("bench", i)
    correia2019[[x]] = read.csv(finp[i])
}

names(correia2019)

save(correia2019, file = "data/correia2019.rda")
