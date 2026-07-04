import csv
path='data/DataSet.csv'
with open(path, newline='', encoding='utf-8') as f:
    reader=csv.reader(f)
    header=next(reader)
    print('COLUMNS:', header)
    for i, row in enumerate(reader):
        if i<5:
            print(row)
        else:
            break
