import ee

PROJECT_ID = "nodal-buckeye-499110-k1"
ee.Authenticate()

ee.Initialize(
    project=PROJECT_ID
)

print("Login OK")