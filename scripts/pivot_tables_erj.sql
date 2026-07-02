-- ============================================================
-- TAKEOFF
-- ============================================================
with
erj_ac as (
	select aircraft_id
	from s7_mdb.aircraft
	where aircraft_type like 'ERJ%'
),
eng_output as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'BRAT')     as BRAT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DELFN')    as DELFN,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DELN1')    as DELN1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'EGTHDM')   as EGTHDM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'EGTHDM_D') as EGTHDM_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE')     as IAIE,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIWG')    as IAIWG,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12')    as PCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1K')    as PCN1K,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_BLED') as PIP_BLED,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_DRAT') as PIP_DRAT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_SLTL') as PIP_SLTL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_VLTO') as PIP_VLTO,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'SLOATL')   as SLOATL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'SLOATL_D') as SLOATL_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25_D') as ZPCN25_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49_D')   as ZT49_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36_D')  as ZWF36_D
	from s7_mdb.engine_raw_output
	join erj_ac using (aircraft_id)
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, engine_position, flight_datetime
),
eng_input as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IHPSOV') as IHPSOV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN12') as ZPCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25') as ZPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPN12R') as ZPN12R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPOIL')  as ZPOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPS3')   as ZPS3,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1AB')  as ZT1AB,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT3')    as ZT3,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49')   as ZT49,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTAMB')  as ZTAMB,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTLA')   as ZTLA,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTOIL')  as ZTOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1F')  as ZVB1F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2R')  as ZVB2R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVSV')   as ZVSV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36')  as ZWF36
	from s7_mdb.engine_input
	join erj_ac using (aircraft_id)
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, engine_position, flight_datetime
),
airc_input as (
	select
		aircraft_id, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAI')       as IAI,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE1')     as IAIE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE2')     as IAIE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE1')      as IBE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE2')      as IBE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBP1')      as IBP1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBP2')      as IBP2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZALT')      as ZALT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1A')      as ZT1A,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVIAS')     as ZVIAS,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP1_8E') as ZWBP1_8E,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP2_8E') as ZWBP2_8E,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZXM')       as ZXM
	from s7_mdb.aircraft_input
	join erj_ac using (aircraft_id)
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, flight_datetime
),
spine as (
	select aircraft_id, engine_position, flight_datetime from eng_input
	union
	select aircraft_id, engine_position, flight_datetime from eng_output
)
select
	s.aircraft_id,
	s.engine_position,
	s.flight_datetime,
	'TAKEOFF'::text as flight_phase,
	-- engine input
	ei.IHPSOV, ei.ZPCN12, ei.ZPCN25, ei.ZPN12R, ei.ZPOIL, ei.ZPS3,
	ei.ZT1AB, ei.ZT3, ei.ZT49, ei.ZTAMB, ei.ZTLA, ei.ZTOIL,
	ei.ZVB1F, ei.ZVB2R, ei.ZVSV, ei.ZWF36,
	-- engine output
	eo.BRAT, eo.DELFN, eo.DELN1, eo.EGTHDM, eo.EGTHDM_D, eo.IAIE, eo.IAIWG,
	eo.PCN12, eo.PCN1K, eo.PIP_BLED, eo.PIP_DRAT, eo.PIP_SLTL, eo.PIP_VLTO,
	eo.SLOATL, eo.SLOATL_D, eo.ZPCN25_D, eo.ZT49_D, eo.ZWF36_D,
	-- aircraft input
	ai.IAI, ai.IAIE1, ai.IAIE2, ai.IBE1, ai.IBE2, ai.IBP1, ai.IBP2,
	ai.ZALT, ai.ZT1A, ai.ZVIAS, ai.ZWBP1_8E, ai.ZWBP2_8E, ai.ZXM
from spine s
left join eng_input  ei using (aircraft_id, engine_position, flight_datetime)
left join eng_output eo using (aircraft_id, engine_position, flight_datetime)
left join airc_input ai using (aircraft_id, flight_datetime);


-- ============================================================
-- CRUISE
-- ============================================================
with
erj_ac as (
	select aircraft_id
	from s7_mdb.aircraft
	where aircraft_type like 'ERJ%'
),
eng_output as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'BRAT')     as BRAT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DEGT')     as DEGT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'EGTC')     as EGTC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GPCN25')   as GPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GWFM')     as GWFM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE')     as IAIE,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIWG')    as IAIWG,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12')    as PCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12I')   as PCN12I,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1K')    as PCN1K,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN2C')    as PCN2C,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_BLED') as PIP_BLED,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_PEM')  as PIP_PEM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_VLCR') as PIP_VLCR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WBI')      as WBI,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WFMP')     as WFMP,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25_D') as ZPCN25_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49_D')   as ZT49_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTLA_D')   as ZTLA_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36_D')  as ZWF36_D
	from s7_mdb.engine_raw_output
	join erj_ac using (aircraft_id)
	where flight_phase = 'CRUISE'
	group by aircraft_id, engine_position, flight_datetime
),
eng_input as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IHPSOV') as IHPSOV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN12') as ZPCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25') as ZPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPN12R') as ZPN12R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPOIL')  as ZPOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPS3')   as ZPS3,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1AB')  as ZT1AB,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT3')    as ZT3,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49')   as ZT49,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTAMB')  as ZTAMB,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTLA')   as ZTLA,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTOIL')  as ZTOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1F')  as ZVB1F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2R')  as ZVB2R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVSV')   as ZVSV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36')  as ZWF36
	from s7_mdb.engine_input
	join erj_ac using (aircraft_id)
	where flight_phase = 'CRUISE'
	group by aircraft_id, engine_position, flight_datetime
),
airc_input as (
	select
		aircraft_id, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE1')     as IAIE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE2')     as IAIE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE1')      as IBE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE2')      as IBE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBP1')      as IBP1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBP2')      as IBP2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZALT')      as ZALT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1A')      as ZT1A,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVIAS')     as ZVIAS,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP1_8E') as ZWBP1_8E,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP2_8E') as ZWBP2_8E,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZXM')       as ZXM
	from s7_mdb.aircraft_input
	join erj_ac using (aircraft_id)
	where flight_phase = 'CRUISE'
	group by aircraft_id, flight_datetime
),
spine as (
	select aircraft_id, engine_position, flight_datetime from eng_input
	union
	select aircraft_id, engine_position, flight_datetime from eng_output
)
select
	s.aircraft_id,
	s.engine_position,
	s.flight_datetime,
	'CRUISE'::text as flight_phase,
	-- engine input
	ei.IHPSOV, ei.ZPCN12, ei.ZPCN25, ei.ZPN12R, ei.ZPOIL, ei.ZPS3,
	ei.ZT1AB, ei.ZT3, ei.ZT49, ei.ZTAMB, ei.ZTLA, ei.ZTOIL,
	ei.ZVB1F, ei.ZVB2R, ei.ZVSV, ei.ZWF36,
	-- engine output
	eo.BRAT, eo.DEGT, eo.EGTC, eo.GPCN25, eo.GWFM, eo.IAIE, eo.IAIWG,
	eo.PCN12, eo.PCN12I, eo.PCN1K, eo.PCN2C,
	eo.PIP_BLED, eo.PIP_PEM, eo.PIP_VLCR, eo.WBI, eo.WFMP,
	eo.ZPCN25_D, eo.ZT49_D, eo.ZTLA_D, eo.ZWF36_D,
	-- aircraft input
	ai.IAIE1, ai.IAIE2, ai.IBE1, ai.IBE2, ai.IBP1, ai.IBP2,
	ai.ZALT, ai.ZT1A, ai.ZVIAS, ai.ZWBP1_8E, ai.ZWBP2_8E, ai.ZXM
from spine s
left join eng_input  ei using (aircraft_id, engine_position, flight_datetime)
left join eng_output eo using (aircraft_id, engine_position, flight_datetime)
left join airc_input ai using (aircraft_id, flight_datetime);
