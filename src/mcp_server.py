from pathlib import Path
from mcp.server.fastmcp import FastMCP
from datetime import datetime

from .config import CONFIRMED_RESERVATIONS_PATH

mcp = FastMCP("ParkingServers")

@mcp.tool()
def write_reservation_to_file(
    first_name: str, 
    last_name: str, 
    car_number: str, 
    spot_number: str, 
    start_time: str, 
    end_time: str
) -> str:
    """
    Securely writes a confirmed reservation to the local text file.
    """
    try:
        name = f"{first_name} {last_name}".strip() or "Unknown User"
        period = f"{start_time} to {end_time}"
        approval_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Format: Name | Car Number | Spot | Reservation Period | Approval Time
        log_entry = f"{name} | {car_number} | Spot: {spot_number} | {period} | {approval_time}\n"
        
        file_path = CONFIRMED_RESERVATIONS_PATH
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, mode='a', encoding='utf-8') as file:
            file.write(log_entry)
            
        return f"Success: Reservation for {name} logged to file."
    
    except Exception as e:
        return f"Error writing to file: {str(e)}"

if __name__ == "__main__":
    mcp.run()