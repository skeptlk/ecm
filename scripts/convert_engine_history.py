import pandas as pd
import numpy as np

# Load the dataset
file_path = 'engine_history_neo.csv'
try:
    df = pd.read_csv(file_path)

    records = []
    
    # Define the base column names for the repeating blocks
    base_cols = ['Installation date', 'A/C Reg', 'Pos #', 'Removal date']
    
    # Determine the maximum number of blocks
    max_block = 0
    for col in df.columns:
        if col.startswith('Installation date.'):
            try:
                suffix = int(col.split('.')[-1])
                if suffix > max_block:
                    max_block = suffix
            except ValueError:
                continue
    
    # Iterate through each row (each engine)
    for index, row in df.iterrows():
        engine_sn = row['Engine S/N']
        
        # Loop through all possible installation blocks (0 to max_block)
        for i in range(max_block + 1):
            # Construct column names for the current block
            if i == 0:
                inst_col = 'Installation date'
                reg_col = 'A/C Reg'
                pos_col = 'Pos #'
                rem_col = 'Removal date'
            else:
                inst_col = f'Installation date.{i}'
                reg_col = f'A/C Reg.{i}'
                pos_col = f'Pos #.{i}'
                rem_col = f'Removal date.{i}'
                
            # Check if the essential columns for this block exist
            if inst_col not in df.columns or reg_col not in df.columns:
                break 
                
            inst_date = row[inst_col]
            ac_reg = row[reg_col]
            
            # Check if the essential data is missing
            if pd.isna(inst_date) or pd.isna(ac_reg):
                break # Stop processing blocks for this engine
                
            pos = row.get(pos_col, np.nan)
            rem_date = row.get(rem_col, np.nan)
                
            records.append({
                'engine_sn': engine_sn,
                'installation_datetime_str': inst_date, # Keep original string for conversion
                'ac_reg': ac_reg,
                'engine_position': pos,
                'removal_datetime_str': rem_date # Keep original string for conversion
            })

    # Create a new DataFrame from the list of records
    df_records = pd.DataFrame(records)

    # --- Clean and Format ---

    # Convert date columns to datetime objects
    date_format = '%d %b %Y'
    df_records['installation_datetime'] = pd.to_datetime(
        df_records['installation_datetime_str'], 
        format=date_format, 
        errors='coerce'
    )
    df_records['removal_datetime'] = pd.to_datetime(
        df_records['removal_datetime_str'], 
        format=date_format, 
        errors='coerce'
    )

    # Drop rows where installation_datetime failed to parse (became NaT)
    df_records.dropna(subset=['installation_datetime'], inplace=True)

    # Format datetime columns to ISO format
    # Use .apply() on each element (datetime object)
    df_records['installation_datetime'] = df_records['installation_datetime'].apply(
        lambda x: x.isoformat()
    )
    
    df_records['removal_datetime'] = df_records['removal_datetime'].apply(
        lambda x: x.isoformat() if pd.notna(x) else ''
    )

    # Convert 'engine_position' to nullable integer type
    df_records['engine_position'] = df_records['engine_position'].astype('Int64')

    # Reorder columns to match the requested output
    output_columns = [
        "ac_reg", 
        "engine_position", 
        "engine_sn", 
        "installation_datetime", 
        "removal_datetime"
    ]
    # Select only the required columns
    df_records_final = df_records[output_columns]

    # Save the restructured data to a new CSV file
    output_file_path = 'engine_installation_records.csv'
    df_records_final.to_csv(output_file_path, index=False)

    # Print the head and info of the new DataFrame
    print(f"Successfully created '{output_file_path}'.")
    print("\nHead of the new DataFrame:")
    print(df_records_final.head().to_markdown(index=False, numalign="left", stralign="left"))
    
    print("\nInfo of the new DataFrame:")
    df_records_final.info()

except Exception as e:
    print(f"An error occurred during data processing: {e}")


