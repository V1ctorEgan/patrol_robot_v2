
import urllib.request, json
url = 'https://api.telegram.org/bot8520957105:AAFoeuJ3VtFAHbmTFUY23GFytnZcTl52mDc/getUpdates'
response = urllib.request.urlopen(url)
data = json.loads(response.read())
print(json.dumps(data, indent=2))
