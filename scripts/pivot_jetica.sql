
with 
eng_input as (
	select 
	  aircraft_id, engine_position, flight_datetime,
	  MAX(case when parameter_name = 'TRMMDR' then COALESCE(value::text) end) as TRMMDR,
	  MAX(case when parameter_name = 'T30' then COALESCE(value::text) end) as T30,
	  MAX(case when parameter_name = 'OIP' then COALESCE(value::text) end) as OIP,
	  MAX(case when parameter_name = 'ITT' then COALESCE(value::text) end) as ITT,
	  MAX(case when parameter_name = 'TATN' then COALESCE(value::text) end) as TATN,
	  MAX(case when parameter_name = 'N1T' then COALESCE(value::text) end) as N1T,
	  MAX(case when parameter_name = 'TAT' then COALESCE(value::text) end) as TAT,
	  MAX(case when parameter_name = 'SAI' then COALESCE(value::text) end) as SAI,
	  MAX(case when parameter_name = 'OIT' then COALESCE(value::text) end) as OIT,
	  MAX(case when parameter_name = 'EBV' then COALESCE(value::text) end) as EBV,
	  MAX(case when parameter_name = 'P30' then COALESCE(value::text) end) as P30,
	  MAX(case when parameter_name = 'APUB' then COALESCE(value::text) end) as APUB,
	  MAX(case when parameter_name = 'WAI' then COALESCE(value::text) end) as WAI,
	  MAX(case when parameter_name = 'EPRA' then COALESCE(value::text) end) as EPRA,
	  MAX(case when parameter_name = 'VBHP' then COALESCE(value::text) end) as VBHP,
	  MAX(case when parameter_name = 'EPRM' then COALESCE(value::text) end) as EPRM,
	  MAX(case when parameter_name = 'N2' then COALESCE(value::text) end) as N2,
	  MAX(case when parameter_name = 'VBN2' then COALESCE(value::text) end) as VBN2,
	  MAX(case when parameter_name = 'TLA' then COALESCE(value::text) end) as TLA,
	  MAX(case when parameter_name = 'FN' then COALESCE(value::text) end) as FN,
	  MAX(case when parameter_name = 'EPRC' then COALESCE(value::text) end) as EPRC,
	  MAX(case when parameter_name = 'MN' then COALESCE(value::text) end) as MN,
	  MAX(case when parameter_name = 'TRA' then COALESCE(value::text) end) as TRA,
	  MAX(case when parameter_name = 'MODE' then COALESCE(value::text) end) as MODE,
	  MAX(case when parameter_name = 'TFAIID' then COALESCE(value::text) end) as TFAIID,
	  MAX(case when parameter_name = 'EAI' then COALESCE(value::text) end) as EAI,
	  MAX(case when parameter_name = 'PALT' then COALESCE(value::text) end) as PALT,
	  MAX(case when parameter_name = 'ITTU' then COALESCE(value::text) end) as ITTU,
	  MAX(case when parameter_name = 'OIPM' then COALESCE(value::text) end) as OIPM,
	  MAX(case when parameter_name = 'FF' then COALESCE(value::text) end) as FF,
	  MAX(case when parameter_name = 'N1' then COALESCE(value::text) end) as N1,
	  MAX(case when parameter_name = 'EEN' then COALESCE(value::text) end) as EEN,
	  MAX(case when parameter_name = 'SMCVGL' then COALESCE(value::text) end) as SMCVGL,
	  MAX(case when parameter_name = 'N2U' then COALESCE(value::text) end) as N2U,
	  MAX(case when parameter_name = 'T25' then COALESCE(value::text) end) as T25,
	  MAX(case when parameter_name = 'TOTEMP' then COALESCE(value::text) end) as TOTEMP,
	  MAX(case when parameter_name = 'VBN1' then COALESCE(value::text) end) as VBN1,
	  MAX(case when parameter_name = 'APUAI' then COALESCE(value::text) end) as APUAI,
	  MAX(case when parameter_name = 'VBLP' then COALESCE(value::text) end) as VBLP,
	  MAX(case when parameter_name = 'PACK' then COALESCE(value::text) end) as PACK,
	  MAX(case when parameter_name = 'P25' then COALESCE(value::text) end) as P25,
	  MAX(case when parameter_name = 'ITTL' then COALESCE(value::text) end) as ITTL
	from jetica.engine_input 
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, engine_position, flight_datetime
), 
airc_input as (
	select 
	  aircraft_id, flight_datetime,
    MAX(case when parameter_name = 'PALT_1' then COALESCE(value::text) end) as PALT_1,
    MAX(case when parameter_name = 'T20_3' then COALESCE(value::text) end) as T20_3,
    MAX(case when parameter_name = 'P20_2' then COALESCE(value::text) end) as P20_2,
    MAX(case when parameter_name = 'T20_2' then COALESCE(value::text) end) as T20_2,
    MAX(case when parameter_name = 'PALT_2' then COALESCE(value::text) end) as PALT_2,
    MAX(case when parameter_name = 'MN_3' then COALESCE(value::text) end) as MN_3,
    MAX(case when parameter_name = 'P20_1' then COALESCE(value::text) end) as P20_1,
    MAX(case when parameter_name = 'T20_1' then COALESCE(value::text) end) as T20_1,
    MAX(case when parameter_name = 'MN_2' then COALESCE(value::text) end) as MN_2,
    MAX(case when parameter_name = 'P20_3' then COALESCE(value::text) end) as P20_3,
    MAX(case when parameter_name = 'HPV' then COALESCE(value::text) end) as HPV,
    MAX(case when parameter_name = 'PALT_3' then COALESCE(value::text) end) as PALT_3,
    MAX(case when parameter_name = 'MN_1' then COALESCE(value::text) end) as MN_1
	from jetica.aircraft_input 
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, flight_datetime
)
select ei.*, ai.* from eng_input ei join airc_input ai on (
	ei.aircraft_id = ai.aircraft_id and ei.flight_datetime = ai.flight_datetime
);

