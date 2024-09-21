



with 
eng_output as (
	select 
	  aircraft_id, engine_position, flight_datetime,
	  MAX(case when parameter_name = 'EGTHDM' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as EGTHDM,
	  MAX(case when parameter_name = 'EGTHDM_D' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as EGTHDM_D,
	  MAX(case when parameter_name = 'IAIE' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IAIE,
	  MAX(case when parameter_name = 'IAIWG' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IAIWG,
	  MAX(case when parameter_name = 'PCN12' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PCN12,
	  MAX(case when parameter_name = 'PCN12I' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PCN12I,
	  MAX(case when parameter_name = 'PCN1AR' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PCN1AR,
	  MAX(case when parameter_name = 'PCN1BR' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PCN1BR,
	  MAX(case when parameter_name = 'PCN1K' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PCN1K,
	  MAX(case when parameter_name = 'PIP_BLED' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PIP_BLED,
	  MAX(case when parameter_name = 'PIP_DRAT' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PIP_DRAT,
	  MAX(case when parameter_name = 'PIP_SLTL' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PIP_SLTL,
	  MAX(case when parameter_name = 'PIP_VLTO' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PIP_VLTO,
	  MAX(case when parameter_name = 'PIP_XN1C' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as PIP_XN1C,
	  MAX(case when parameter_name = 'SLOATL' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as SLOATL,
	  MAX(case when parameter_name = 'SLOATL_D' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as SLOATL_D,
	  MAX(case when parameter_name = 'WBE' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as WBE,
	  MAX(case when parameter_name = 'ZPCN25_D' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPCN25_D,
	  MAX(case when parameter_name = 'ZT49_D' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZT49_D,
	  MAX(case when parameter_name = 'ZWF36_D' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZWF36_D
	from s7_mdb.engine_raw_output 
	where flight_phase = 'TAKEOFF' and
		aircraft_id IN (select aircraft_id from s7_mdb.aircraft a where a.aircraft_type like 'B737%')
	group by aircraft_id, engine_position, flight_datetime
), 
eng_input as (
	select 
	  aircraft_id, engine_position, flight_datetime,
	  MAX(case when parameter_name = 'IHPSOV' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IHPSOV,
	  MAX(case when parameter_name = 'ZHPTAC' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZHPTAC,
	  MAX(case when parameter_name = 'ZLPTAC' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZLPTAC,
	  MAX(case when parameter_name = 'ZPCN12' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPCN12,
	  MAX(case when parameter_name = 'ZPCN25' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPCN25,
	  MAX(case when parameter_name = 'ZPHSF' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPHSF,
	  MAX(case when parameter_name = 'ZPHSR' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPHSR,
	  MAX(case when parameter_name = 'ZPN12R' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPN12R,
	  MAX(case when parameter_name = 'ZPOIL' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPOIL,
	  MAX(case when parameter_name = 'ZPS3' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZPS3,
	  MAX(case when parameter_name = 'ZT1AB' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZT1AB,
	  MAX(case when parameter_name = 'ZT3' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZT3,
	  MAX(case when parameter_name = 'ZT49' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZT49,
	  MAX(case when parameter_name = 'ZTAMB' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZTAMB,
	  MAX(case when parameter_name = 'ZTLA' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZTLA,
	  MAX(case when parameter_name = 'ZTNAC' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZTNAC,
	  MAX(case when parameter_name = 'ZTOIL' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZTOIL,
	  MAX(case when parameter_name = 'ZVB1F' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZVB1F,
	  MAX(case when parameter_name = 'ZVB1R' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZVB1R,
	  MAX(case when parameter_name = 'ZVB2F' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZVB2F,
	  MAX(case when parameter_name = 'ZVB2R' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZVB2R,
	  MAX(case when parameter_name = 'ZVSV' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZVSV,
	  MAX(case when parameter_name = 'ZWF36' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZWF36
	from s7_mdb.engine_input 
	where flight_phase = 'TAKEOFF' and
		aircraft_id IN (select aircraft_id from s7_mdb.aircraft a where a.aircraft_type like 'B737%')
	group by aircraft_id, engine_position, flight_datetime
), 
airc_input as (
	select 
	  aircraft_id, flight_datetime,
    MAX(case when parameter_name = 'IAIE2' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IAIE2,
    MAX(case when parameter_name = 'IBE2' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IBE2,
    MAX(case when parameter_name = 'IBE1' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IBE1,
    MAX(case when parameter_name = 'CAS' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as CAS,
    MAX(case when parameter_name = 'ZALT' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZALT,
    MAX(case when parameter_name = 'IAIE1' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IAIE1,
    MAX(case when parameter_name = 'AGW' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as AGW,
    MAX(case when parameter_name = 'IBP1' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IBP1,
    MAX(case when parameter_name = 'ZT1A' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZT1A,
    MAX(case when parameter_name = 'IBP2' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IBP2,
    MAX(case when parameter_name = 'IVS12' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IVS12,
    MAX(case when parameter_name = 'ZXM' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as ZXM,
    MAX(case when parameter_name = 'IAI' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as IAI,
    MAX(case when parameter_name = 'SAT' then COALESCE(float_value::text, integer_value::text, char_value::text) end) as SAT
	from s7_mdb.aircraft_input 
	where flight_phase = 'TAKEOFF' and
		aircraft_id IN (select aircraft_id from s7_mdb.aircraft a where a.aircraft_type like 'B737%')
	group by aircraft_id, flight_datetime
)
select ei.*, eo.*, ai.* from eng_input ei join eng_output eo on (
	ei.aircraft_id = eo.aircraft_id and ei.engine_position = eo.engine_position and ei.flight_datetime = eo.flight_datetime
) join airc_input ai on (
	ei.aircraft_id = ai.aircraft_id and ei.flight_datetime = ai.flight_datetime
);

