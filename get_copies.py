import pandas
file=pandas.read_csv("training_data.csv")
data=pandas.DataFrame(file)
print(data.head(0))
