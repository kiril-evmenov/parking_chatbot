import sys
import logging
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import SQLITE_PATH, MCP_SERVER_MODULE

# db_tools.py
import sqlite3
from datetime import datetime
import logging


def save_reservation_to_sqlite(res_data: dict) -> str:
    """
    Inserts the confirmed reservation into the database with a DATETIME approval_time.
    """
    conn = None
    try:
        conn = sqlite3.connect(SQLITE_PATH)
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        
        cursor.execute('''
            INSERT INTO Reservations 
            (first_name, last_name, space_id, car_number, start_time, end_time)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            res_data.get('first_name'),
            res_data.get('last_name'),
            res_data.get('space_id'),
            res_data.get('car_number'),
            res_data.get('start_time'),
            res_data.get('end_time'),
        ))

        conn.commit()
        return "Database insertion successful."
        
    except Exception as e:
        logging.error(f"Database Error: {e}")
        return f"Failed to insert into database: {e}"
    finally:
        if conn is not None:
            conn.close()
    

async def db_recording_node(state):
    """
    Node 3: Writes data via an external MCP Server AND a local SQLite tool.
    """
    decision = state.get("admin_decision")
    res_data = state.get("reservation_data") or {}
    
    if decision == "APPROVED" and res_data:
        logging.info("Admin approved. Executing MCP Server and SQLite tools...")
        
        try:
            server_params = StdioServerParameters(
                command=sys.executable,
                args=["-m", MCP_SERVER_MODULE],
            )
            
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    
                    mcp_result = await session.call_tool(
                        "write_reservation_to_file",
                        arguments={
                            "first_name": res_data.get("first_name", ""),
                            "last_name": res_data.get("last_name", ""),
                            "car_number": res_data.get("car_number", ""),
                            "spot_number": res_data.get("spot_number", "Unknown"),
                            "start_time": res_data.get("start_time", ""),
                            "end_time": res_data.get("end_time", "")
                        }
                    )
                    logging.info(f"MCP Server Response: {mcp_result.content}")
                    
        except Exception as e:
            logging.error(f"MCP Server Error: {e}")


        db_result = save_reservation_to_sqlite(res_data)
        logging.info(f"SQLite DB Response: {db_result}")

    return {}