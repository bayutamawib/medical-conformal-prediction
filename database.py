import os
import re
import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import Disposition, Format
from dotenv import load_dotenv

load_dotenv()

class DatabricksEngine:
    def __init__(self):
        # Parse the proper hostname from DATABRICKS_HOST (which may be a JDBC URL)
        raw_host = os.getenv("DATABRICKS_HOST", "")
        if "://" in raw_host:
            # Extract hostname from JDBC URL like: jdbc:databricks://host:443/...
            match = re.search(r"://([^/:;]+)", raw_host)
            host = f"https://{match.group(1)}" if match else raw_host
        else:
            host = raw_host if raw_host.startswith("https://") else f"https://{raw_host}"

        # Inisialisasi client Databricks menggunakan SDK resmi
        self.w = WorkspaceClient(
            host=host,
            token=os.getenv("DATABRICKS_TOKEN")
        )

        # Extract warehouse_id from HTTP_PATH: /sql/1.0/warehouses/<id>
        http_path = os.getenv("DATABRICKS_HTTP_PATH", "")
        self.warehouse_id = http_path.rstrip("/").split("/")[-1]

        self.table_name = "default.medical_cases"

    def get_schema_info(self) -> str:
        """
        Mengambil skema tabel langsung dari Unity Catalog / Hive Metastore Databricks
        agar bisa dikirim ke LLM sebagai panduan context.
        """
        try:
            # Jalankan perintah DESCRIBE lewat Databricks Statement Execution API
            response = self.w.statement_execution.execute_statement(
                warehouse_id=self.warehouse_id,
                statement=f"DESCRIBE {self.table_name}",
                wait_timeout="30s",
            )

            # Parsing hasil skema menjadi teks string untuk LLM
            schema_text = f"Table Name: {self.table_name}\nColumns:\n"
            if response.result and response.result.data_array:
                for row in response.result.data_array:
                    col_name = row[0] if len(row) > 0 else ""
                    col_type = row[1] if len(row) > 1 else ""
                    schema_text += f" - {col_name} ({col_type})\n"
            return schema_text
        except Exception as e:
            # Fallback: return hardcoded schema so LLM still has context
            return (
                f"Table Name: {self.table_name}\nColumns:\n"
                " - case_id (VARCHAR)\n"
                " - specialty (VARCHAR)\n"
                " - input_type (VARCHAR)\n"
                " - transcription_text (TEXT)\n"
                " - age (INT)\n"
            )
    
    def execute_query(self, sql_query: str) -> pd.DataFrame:
        """
        Mengeksekusi query SQL SELECT ke Databricks SQL Warehouse 
        dan mengembalikan hasilnya dalam bentuk Pandas DataFrame.
        """
        response = self.w.statement_execution.execute_statement(
            warehouse_id=self.warehouse_id,
            statement=sql_query,
            wait_timeout="30s",
        )
        
        # Ambil kolom dari hasil
        columns = []
        if response.manifest and response.manifest.schema and response.manifest.schema.columns:
            columns = [col.name for col in response.manifest.schema.columns]

        # Ambil data barisnya
        data_rows = []
        if response.result and response.result.data_array:
            for row in response.result.data_array:
                data_rows.append(list(row))
        
        # Save tabel ke dalam bentuk Pandas DataFrame
        df = pd.DataFrame(data_rows, columns=columns)
        return df