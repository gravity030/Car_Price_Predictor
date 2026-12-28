import json
with open('options.json','r') as file:
    t=json.load(file)
print(len(t))
car_company=''.join(f'<option value={val}>{val}</option' for val in t['car_company'])
name=''.join(f'<option value={val}>{val}</option' for val in t['name'])
fuel=''.join(f'<option value={val}>{val}</option' for val in t['fuel'])
seller_type=''.join(f'<option value={val}>{val}</option' for val in t['seller_type'])
transmission=''.join(f'<option value={val}>{val}</option' for val in t['transmission'])
owner=''.join(f'<option value={val}>{val}</option' for val in t['owner'])

