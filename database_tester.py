import pickle
import pprint

filepath = 'stock_data.pkl'
try:
    with open(filepath, 'rb') as file:
        data = pickle.load(file)
        print("loaded data")
        pprint.pprint(data)
except Exception as e:
    print(f"An error occured: {e}")
