-- ============================================================
-- TAKEOFF
-- ============================================================
with
a320_ac as (
	select aircraft_id
	from s7_mdb.aircraft
	where aircraft_type like 'A320%'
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
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12I')   as PCN12I,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1AR')   as PCN1AR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1BR')   as PCN1BR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1K')    as PCN1K,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_BLED') as PIP_BLED,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_DRAT') as PIP_DRAT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_SLTL') as PIP_SLTL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_VLTO') as PIP_VLTO,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_XN1C') as PIP_XN1C,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'SLOATL')   as SLOATL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'SLOATL_D') as SLOATL_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WBE')      as WBE,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25_D') as ZPCN25_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49_D')   as ZT49_D
	from s7_mdb.engine_raw_output
	join a320_ac using (aircraft_id)
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, engine_position, flight_datetime
),
eng_input as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN12') as ZPCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25') as ZPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPHSF')  as ZPHSF,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPHSR')  as ZPHSR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49')   as ZT49,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1F')  as ZVB1F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1R')  as ZVB1R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2F')  as ZVB2F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2R')  as ZVB2R
	from s7_mdb.engine_input
	join a320_ac using (aircraft_id)
	where flight_phase = 'TAKEOFF'
	group by aircraft_id, engine_position, flight_datetime
),
airc_input as (
	select
		aircraft_id, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'AGW')   as AGW,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'CAS')   as CAS,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAI')   as IAI,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE1') as IAIE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IAIE2') as IAIE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE1')  as IBE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE2')  as IBE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IVS12') as IVS12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZALT')  as ZALT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1A')  as ZT1A,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP1') as ZWBP1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP2') as ZWBP2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZXM')   as ZXM
	from s7_mdb.aircraft_input
	join a320_ac using (aircraft_id)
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
	ei.ZPCN12, ei.ZPCN25, ei.ZPHSF, ei.ZPHSR, ei.ZT49,
	ei.ZVB1F, ei.ZVB1R, ei.ZVB2F, ei.ZVB2R,
	-- engine output
	eo.BRAT, eo.DELFN, eo.DELN1, eo.EGTHDM, eo.EGTHDM_D, eo.IAIE, eo.IAIWG,
	eo.PCN12, eo.PCN12I, eo.PCN1AR, eo.PCN1BR, eo.PCN1K,
	eo.PIP_BLED, eo.PIP_DRAT, eo.PIP_SLTL, eo.PIP_VLTO, eo.PIP_XN1C,
	eo.SLOATL, eo.SLOATL_D, eo.WBE, eo.ZPCN25_D, eo.ZT49_D,
	-- aircraft input
	ai.AGW, ai.CAS, ai.IAI, ai.IAIE1, ai.IAIE2, ai.IBE1, ai.IBE2,
	ai.IVS12, ai.ZALT, ai.ZT1A, ai.ZWBP1, ai.ZWBP2, ai.ZXM
from spine s
left join eng_input  ei using (aircraft_id, engine_position, flight_datetime)
left join eng_output eo using (aircraft_id, engine_position, flight_datetime)
left join airc_input ai using (aircraft_id, flight_datetime);


-- ============================================================
-- CRUISE
-- ============================================================
with
a320_ac as (
	select aircraft_id
	from s7_mdb.aircraft
	where aircraft_type like 'A320%'
),
eng_output as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'BRAT')     as BRAT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DEGT')     as DEGT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DELVSV')   as DELVSV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'DPOIL')    as DPOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'EGTC')     as EGTC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'EGTHDM')   as EGTHDM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GEGTMC')   as GEGTMC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GN2MC')    as GN2MC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GPCN25')   as GPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'GWFM')     as GWFM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12')    as PCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN12I')   as PCN12I,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN1K')    as PCN1K,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PCN2C')    as PCN2C,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_BLED') as PIP_BLED,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_DVSV') as PIP_DVSV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_ETOP') as PIP_ETOP,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_OILM') as PIP_OILM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_PEM')  as PIP_PEM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_VLCR') as PIP_VLCR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'PIP_XN1C') as PIP_XN1C,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'SLOATL')   as SLOATL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'VSVNOM')   as VSVNOM,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WBE')      as WBE,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WBI')      as WBI,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'WFMP')     as WFMP,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25_D') as ZPCN25_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49_D')   as ZT49_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTNAC_D')  as ZTNAC_D,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36_D')  as ZWF36_D
	from s7_mdb.engine_raw_output
	join a320_ac using (aircraft_id)
	where flight_phase = 'CRUISE'
	group by aircraft_id, engine_position, flight_datetime
),
eng_input as (
	select
		aircraft_id, engine_position, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZHPTAC') as ZHPTAC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZLPTAC') as ZLPTAC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN12') as ZPCN12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPCN25') as ZPCN25,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPHSF')  as ZPHSF,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPHSR')  as ZPHSR,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZPOIL')  as ZPOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT49')   as ZT49,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTNAC')  as ZTNAC,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZTOIL')  as ZTOIL,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1F')  as ZVB1F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB1R')  as ZVB1R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2F')  as ZVB2F,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVB2R')  as ZVB2R,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZVSV')   as ZVSV,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWF36')  as ZWF36
	from s7_mdb.engine_input
	join a320_ac using (aircraft_id)
	where flight_phase = 'CRUISE'
	group by aircraft_id, engine_position, flight_datetime
),
airc_input as (
	select
		aircraft_id, flight_datetime,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'AGW')   as AGW,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'CAS')   as CAS,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE1')  as IBE1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IBE2')  as IBE2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'IVS12') as IVS12,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZALT')  as ZALT,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZT1A')  as ZT1A,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP1') as ZWBP1,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZWBP2') as ZWBP2,
		MAX(COALESCE(float_value, integer_value::double precision)) FILTER (WHERE parameter_name = 'ZXM')   as ZXM
	from s7_mdb.aircraft_input
	join a320_ac using (aircraft_id)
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
	ei.ZHPTAC, ei.ZLPTAC, ei.ZPCN12, ei.ZPCN25, ei.ZPHSF, ei.ZPHSR,
	ei.ZPOIL, ei.ZT49, ei.ZTNAC, ei.ZTOIL,
	ei.ZVB1F, ei.ZVB1R, ei.ZVB2F, ei.ZVB2R, ei.ZVSV, ei.ZWF36,
	-- engine output
	eo.BRAT, eo.DEGT, eo.DELVSV, eo.DPOIL, eo.EGTC, eo.EGTHDM,
	eo.GEGTMC, eo.GN2MC, eo.GPCN25, eo.GWFM,
	eo.PCN12, eo.PCN12I, eo.PCN1K, eo.PCN2C,
	eo.PIP_BLED, eo.PIP_DVSV, eo.PIP_ETOP, eo.PIP_OILM, eo.PIP_PEM, eo.PIP_VLCR, eo.PIP_XN1C,
	eo.SLOATL, eo.VSVNOM, eo.WBE, eo.WBI, eo.WFMP,
	eo.ZPCN25_D, eo.ZT49_D, eo.ZTNAC_D, eo.ZWF36_D,
	-- aircraft input
	ai.AGW, ai.CAS, ai.IBE1, ai.IBE2, ai.IVS12,
	ai.ZALT, ai.ZT1A, ai.ZWBP1, ai.ZWBP2, ai.ZXM
from spine s
left join eng_input  ei using (aircraft_id, engine_position, flight_datetime)
left join eng_output eo using (aircraft_id, engine_position, flight_datetime)
left join airc_input ai using (aircraft_id, flight_datetime);
