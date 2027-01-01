from fastapi import FastAPI


# Initialize FastAPI application
app = FastAPI(
    title="Smart eCommerce Store Manager",
    version="1.0.0"
)




# Basic endpoint to check if the server is running
@app.get("/")
def home():
    
    return {
        "message": "Store API is running"
    }